"""Train the registered nine-clip G1 tracking arms on a fixed global budget."""

import argparse
import json
import os
import subprocess
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import cast

import torch
import torch.distributed as dist
import torchrunx
from torch.utils.tensorboard import SummaryWriter

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
from mjlab.tasks.blind_tracking.env_cfg import (
  FULL_TASK,
  TASKS,
  make_env_cfg,
  resolve_motion_file,
)
from mjlab.tasks.blind_tracking.evaluation import isolated_export_check
from mjlab.tasks.blind_tracking.mdp import motion, terminal_cause
from mjlab.tasks.blind_tracking.motion import (
  DEFAULT_MOTION_FILE,
  BlindTrackingMotionCfg,
  file_sha256,
  motion_digests,
  validate_motions,
)
from mjlab.tasks.blind_tracking.policy import ARMS, ORACLES, export_actor
from mjlab.tasks.blind_tracking.reset_fit import fit_reset_estimator
from mjlab.tasks.blind_tracking.rl import (
  BlindActor,
  BlindOptions,
  BlindTrackingRunner,
  independent_seed,
  make_runner_cfg,
)
from mjlab.tasks.blind_tracking.staged import (
  StagedTraining,
  TrainingPhase,
  configure_staged_parameters,
  oracle_probability,
  rollout_action,
  training_phase,
)
from mjlab.tasks.blind_tracking.targets import AuxiliaryHeads
from mjlab.utils.torch import configure_torch_backends


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("task", choices=TASKS)
  parser.add_argument("--arm", choices=ARMS, required=True)
  parser.add_argument("--seed", type=int)
  parser.add_argument("--budget", choices=("smoke", "pilot", "confirm"))
  parser.add_argument("--profile", action="store_true")
  parser.add_argument("--gpus", type=int, choices=(1, 2, 4), default=1)
  parser.add_argument("--motion-file", default=DEFAULT_MOTION_FILE)
  parser.add_argument("--log-root", default="logs/blind_tracking")
  parser.add_argument("--sampler", choices=("uniform", "hard"), default="uniform")
  parser.add_argument("--teacher")
  parser.add_argument("--oracle", "--oracle-run")
  parser.add_argument(
    "--recipe", choices=("ppo", "oracle-dagger", "reset-fit"), default="ppo"
  )
  parser.add_argument("--graft", choices=("dual", "fifo", "selective", "odom"))
  parser.add_argument("--resume")
  parser.add_argument("--future-include-nav", action="store_true")
  parser.add_argument("--aux-weight", type=float, default=0.1)
  parser.add_argument("--aux-grad-cap", action="store_true")
  parser.add_argument("--detach-explicit", action="store_true")
  parser.add_argument(
    "--staged-trunk-lr-scale",
    type=float,
    default=0.1,
    help="Scale the staged PPO trunk learning rate, or use zero to keep it frozen.",
  )
  parser.add_argument("--mini-batches", type=int, choices=(4, 8), default=4)
  parser.add_argument("--epochs", type=int)
  parser.add_argument("--global-envs", type=int)
  parser.add_argument("--steps", type=int)
  parser.add_argument("--iterations", type=int)
  args = parser.parse_args()
  fitting = args.recipe == "reset-fit"
  if args.seed is None:
    args.seed = 677 if fitting else 42
  if (args.arm == "reset-moe") != fitting:
    parser.error("--arm reset-moe and --recipe reset-fit must be used together")
  if fitting:
    if not args.oracle:
      parser.error("reset-fit requires a same-scope MoE-T1 --oracle-run")
    if args.gpus != 1 or args.resume or int(os.environ.get("WORLD_SIZE", "1")) != 1:
      parser.error("reset-fit is a single-GPU offline fit from scratch")
  elif args.budget is None:
    parser.error("--budget is required for simulator training")
  if args.arm == "staged" and args.graft is None and not (args.teacher and args.oracle):
    parser.error("staged requires both a same-scope --teacher and --oracle")
  if not 0 <= args.staged_trunk_lr_scale <= 1:
    parser.error("--staged-trunk-lr-scale must be in [0, 1]")
  if args.graft and (args.arm != "staged" or not args.resume):
    parser.error("--graft requires --arm staged and --resume from the 80% checkpoint")
  if args.recipe == "oracle-dagger" and (
    args.arm not in ("spec-t1", "moe-t1") or args.teacher is None
  ):
    parser.error("oracle-dagger requires spec-t1 or moe-t1 and a T0 --teacher")
  if args.arm == "t0-latent" and args.teacher is None:
    parser.error("t0-latent requires a same-scope T0 --teacher")
  if args.sampler == "hard" and args.task != FULL_TASK:
    parser.error("hard starts are defined only for the full task")
  if args.budget != "smoke" and any((args.global_envs, args.steps, args.iterations)):
    parser.error("geometry and iteration overrides are available for smoke runs")
  return args


def geometry(args: argparse.Namespace) -> tuple[int, int, int, int]:
  full = args.task == FULL_TASK
  staged = args.arm == "staged" and not args.graft
  # Preserve 98,304 decisions per excerpt update with a longer staged sequence.
  excerpt_steps = 48 if args.arm == "staged" else 24
  standard = (2048, 192) if full else (98304 // excerpt_steps, excerpt_steps)
  if args.budget == "smoke":
    envs, steps = standard if args.profile else (64, 32 if full else excerpt_steps)
    return (
      args.global_envs or envs,
      args.steps or steps,
      args.iterations or (5 if staged else 2),
      args.epochs or 1,
    )
  envs, steps = standard
  iterations = (625 if full else 2500) * (3 if args.budget == "confirm" else 1)
  return envs, steps, iterations, args.epochs or 5


def checkpoint_path(path: str) -> Path:
  location = Path(path)
  return location / "final.pt" if location.is_dir() else location


def load_source(
  path: str, arm: str, task: str, device: str, fingerprints: dict
) -> tuple[BlindActor, dict]:
  checkpoint = checkpoint_path(path)
  manifest = json.loads((checkpoint.parent / "run_manifest.json").read_text())
  if (manifest["task"], manifest["arm"]) != (task, arm):
    raise ValueError(f"{checkpoint} is not a same-scope {arm} run")
  validate_motions(fingerprints, manifest["motion"])
  model = (
    BlindActor(
      BlindOptions(
        arm=arm,
        full=task == FULL_TASK,
      )
    )
    .to(device)
    .eval()
  )
  model.load_state_dict(
    torch.load(checkpoint, map_location=device, weights_only=True)["actor_state_dict"]
  )
  model.requires_grad_(False)
  return model, {
    "checkpoint": str(checkpoint.resolve()),
    "sha256": file_sha256(checkpoint),
    "arm": arm,
    "seed": manifest["seed"],
    "recipe": manifest["cli"]["recipe"],
    "global_transitions": manifest["global_transitions"],
  }


def write_manifest(path: Path, payload: dict) -> None:
  temp = path.with_suffix(".tmp")
  temp.write_text(json.dumps(payload, indent=2) + "\n")
  temp.replace(path)


def run_reset_fit(args: argparse.Namespace, log_dir: Path) -> None:
  configure_torch_backends(allow_tf32=False)
  device = "cuda:0"
  fingerprints = motion_digests(resolve_motion_file(args.motion_file))
  oracle, source = load_source(args.oracle, "moe-t1", args.task, device, fingerprints)
  options = BlindOptions(args.arm, args.task == FULL_TASK)
  torch.manual_seed(args.seed)
  model = BlindActor(options).to(device).eval().requires_grad_(False)
  core = model.core
  core.load_moe_controller(oracle.core)
  aux = AuxiliaryHeads(core.arm, core.seconds, 36, False)
  fit = fit_reset_estimator(core.reset_estimator, fingerprints["path"], core.full)
  log_dir.mkdir(parents=True, exist_ok=False)
  torch.save(
    {
      "options": asdict(options),
      "actor_state_dict": model.state_dict(),
      "aux_state_dict": aux.state_dict(),
    },
    log_dir / "final.pt",
  )
  export_actor(core, log_dir / "actor.pt")
  isolated_export_check(log_dir / "actor.pt")
  manifest = {
    "task": args.task,
    "arm": args.arm,
    "seed": args.seed,
    "budget": args.recipe,
    "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "motion": fingerprints,
    "oracle": source,
    "cli": vars(args),
    "options": asdict(options),
    "gpu": torch.cuda.get_device_name(device),
    "world_size": 1,
    "deployed_parameters": sum(p.numel() for p in core.parameters()),
    "training_parameters": sum(p.numel() for p in core.reset_estimator.parameters()),
    "deployment": True,
    "isolated_export_passed": True,
    "global_transitions": 0,
    "session_transitions": 0,
    **fit,
  }
  write_manifest(log_dir / "run_manifest.json", manifest)
  print(json.dumps(fit), flush=True)
  print(f"Finished {log_dir}", flush=True)


def run(args: argparse.Namespace, log_dir: Path) -> None:
  rank = int(os.environ.get("RANK", "0"))
  local_rank = int(os.environ.get("LOCAL_RANK", "0"))
  world_size = int(os.environ.get("WORLD_SIZE", "1"))
  if world_size not in (1, 2, 4):
    raise ValueError("Expected one, two, or four GPU ranks")
  global_envs, steps, iterations, epochs = geometry(args)
  if global_envs % (world_size * args.mini_batches):
    raise ValueError(
      "Global environments must divide evenly across ranks and minibatches"
    )
  torch.cuda.set_device(local_rank)
  device = f"cuda:{local_rank}"
  configure_torch_backends(allow_tf32=False)
  seed = independent_seed(args.seed, rank, "simulator")
  staged = args.arm == "staged" and args.graft is None
  if staged and (iterations < 5 or iterations % 5):
    raise ValueError("Staged training needs a positive multiple of five updates")
  has_supervision = staged or args.recipe == "oracle-dagger" or args.arm == "t0-latent"
  cfg = make_env_cfg(
    args.task,
    args.arm,
    motion_file=args.motion_file,
    sampler=args.sampler,
    teacher_geometry=has_supervision,
  )
  cfg.scene.num_envs = global_envs // world_size
  cfg.seed = seed
  command = cast(BlindTrackingMotionCfg, cfg.commands["motion"])
  command.seed = independent_seed(args.seed, rank, "rsi")
  options = BlindOptions(
    args.arm,
    args.task == FULL_TASK,
    args.future_include_nav,
    args.aux_weight,
    args.aux_grad_cap,
    args.detach_explicit,
    args.graft,
    args.staged_trunk_lr_scale,
  )
  checkpoint = checkpoint_path(args.resume) if args.resume else None
  if checkpoint is not None and args.arm in ("staged", "hier-time"):
    options.match_checkpoint_hierarchy(
      torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    )
  runner_cfg = make_runner_cfg(options)
  runner_cfg.seed = seed
  runner_cfg.num_steps_per_env = steps
  runner_cfg.max_iterations = iterations
  runner_cfg.algorithm.num_mini_batches = args.mini_batches
  runner_cfg.algorithm.num_learning_epochs = epochs
  if rank == 0:
    log_dir.mkdir(parents=True, exist_ok=True)
    fingerprints = motion_digests(command.motion_file)
  else:
    fingerprints = None

  env = ManagerBasedRlEnv(cfg, device=device)
  wrapped = RslRlVecEnvWrapper(env)
  runner = BlindTrackingRunner(wrapped, asdict(runner_cfg), str(log_dir), device)
  alg = runner.blind_algorithm
  alg.action_rng.manual_seed(independent_seed(args.seed, rank, "actions"))
  if fingerprints is None:
    fingerprints = motion_digests(command.motion_file)
  sources = {}
  supervisor = None
  oracle = None
  if has_supervision:
    teacher, sources["teacher"] = load_source(
      args.teacher, "t0", args.task, device, fingerprints
    )
    if args.arm == "t0-latent":
      alg.latent_teacher = teacher
    else:
      if staged:
        oracle, sources["oracle"] = load_source(
          args.oracle, "moe-t1", args.task, device, fingerprints
        )
      supervisor = StagedTraining(
        alg,
        teacher,
        oracle,
        independent_seed(args.seed, rank, "dagger"),
      )
  start = 0
  if checkpoint is not None:
    load_cfg = (
      None
      if not args.graft
      else {
        "actor": True,
        "critic": True,
        "optimizer": False,
        "iteration": True,
      }
    )
    runner.load(
      str(checkpoint), load_cfg=load_cfg, strict=not args.graft, map_location=device
    )
    start = alg.completed_updates
    if args.graft and start != iterations * 4 // 5:
      raise ValueError("The graft must use its parent budget's 80% checkpoint")
  if start >= iterations:
    raise ValueError(
      "Resume checkpoint already meets the requested total update budget"
    )
  if oracle is not None and training_phase(start - 1, iterations) != TrainingPhase.PPO:
    alg.core.load_moe_controller(oracle.core)
  if world_size > 1:
    alg.broadcast_parameters()
  alg.train_mode()
  obs = wrapped.get_observations()
  manifest = {
    "task": args.task,
    "arm": args.arm,
    "seed": args.seed,
    "budget": args.budget,
    "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "motion": fingerprints,
    **sources,
    "cli": vars(args),
    "options": asdict(options),
    "gpu": torch.cuda.get_device_name(local_rank),
    "world_size": world_size,
    "global_envs": global_envs,
    "envs_per_rank": env.num_envs,
    "rollout_steps": steps,
    "epochs": epochs,
    "minibatches": args.mini_batches,
    "iterations": iterations,
    "deployed_parameters": sum(p.numel() for p in alg.core.parameters()),
    "training_parameters": sum(
      p.numel()
      for model in (alg.blind_actor, alg.aux, alg.blind_critic)
      for p in model.parameters()
      if p.requires_grad
    )
    + (sum(p.numel() for p in alg.bayes.parameters()) if alg.bayes else 0),
    "memory_parameters": (
      sum(p.numel() for p in alg.core.memory.parameters())
      if alg.core.memory_mode is not None
      else 0
    ),
    "deployment": args.arm not in ORACLES,
    "clip_lengths": motion(env).slice_lengths.tolist(),
    "completed_updates": start,
    "metrics": [],
  }
  manifest_path = log_dir / "run_manifest.json"
  writer = SummaryWriter(log_dir) if rank == 0 else None
  if rank == 0:
    write_manifest(manifest_path, manifest)
    print(f"Run directory {log_dir}", flush=True)
  exposure = torch.zeros(6, 9, device=device, dtype=torch.long)
  motion_term = motion(env)
  last_phase = None
  torch.cuda.reset_peak_memory_stats()
  for iteration in range(start, iterations):
    phase = (
      training_phase(iteration, iterations)
      if staged
      else (
        TrainingPhase.STUDENT_DAGGER
        if args.recipe == "oracle-dagger"
        else TrainingPhase.PPO
      )
    )
    if phase != last_phase:
      if args.arm == "staged":
        configure_staged_parameters(alg, phase)
      if (
        staged
        and phase == TrainingPhase.PPO
        and training_phase(iteration - 1, iterations) != TrainingPhase.PPO
      ):
        alg.begin_staged_ppo()
        obs, _ = wrapped.reset()
        alg.blind_actor.reset()
    last_phase = phase
    probability = oracle_probability(phase, iteration, iterations) if staged else 0.0
    rollout_std = float(alg.blind_actor.distribution.std_param.detach().mean())
    initial_lr = alg.learning_rate
    t0 = time.perf_counter()
    rollout_exposure = torch.zeros_like(exposure)
    position_stats = torch.zeros(2, device=device, dtype=torch.float64)
    with torch.no_grad():
      for _ in range(steps):
        actions = rollout_action(alg, supervisor, phase, obs, probability)
        clip, frame, _, age = obs["aux_targets", "indices"].unbind(-1)
        obs, reward, done, extras = wrapped.step(actions)
        alg.process_env_step(obs, reward, done, extras)
        if phase != TrainingPhase.PPO:
          assert supervisor is not None
          supervisor.reset(done)
        terms = env.termination_manager
        cause = terminal_cause(
          terms.get_term("tracking_failed") | terms.get_term("nonfinite"),
          terms.get_term("motion_end"),
          env.reset_time_outs,
        )
        for counts, mask in zip(
          rollout_exposure,
          (
            torch.ones_like(done),
            age == 0,
            (age == 0) & (frame == 0),
            cause == 1,
            cause == 2,
            cause == 3,
          ),
          strict=True,
        ):
          counts.scatter_add_(0, clip, mask.long())
        position_error = motion_term.last_step_body_pos_error
        finite = position_error.isfinite()
        position_stats[0] += torch.where(finite, position_error, 0.0).sum()
        position_stats[1] += finite.sum()
      if phase == TrainingPhase.PPO or (
        staged and phase == TrainingPhase.STUDENT_DAGGER
      ):
        alg.compute_returns(obs)
    exposure += rollout_exposure
    rollout_stats = torch.cat(
      (
        alg.storage.rewards.sum(dtype=torch.float64).reshape(1),
        alg.storage.dones.sum(dtype=torch.float64).reshape(1),
        position_stats,
        rollout_exposure[3:].sum(dim=1).double(),
      )
    )
    if world_size > 1:
      dist.all_reduce(rollout_stats)
    torch.cuda.synchronize()
    collection = time.perf_counter() - t0
    t1 = time.perf_counter()
    if phase == TrainingPhase.PPO:
      scalars = alg.update()
    else:
      assert supervisor is not None
      scalars = supervisor.update(phase)
    torch.cuda.synchronize()
    learning = time.perf_counter() - t1
    if rank == 0:
      reward, dones, pos_sum, pos_count, fails, ends, timeouts = rollout_stats.tolist()
      peak = torch.cuda.max_memory_allocated()
      transitions = global_envs * steps
      record = {
        "update": iteration + 1,
        "phase": phase.name,
        "teacher_probability": probability,
        "rollout_action_std": rollout_std,
        "initial_learning_rate": initial_lr,
        "learning_rate": alg.learning_rate,
        "collect_s": collection,
        "learn_s": learning,
        "transitions_per_s": transitions / (collection + learning),
        "peak_allocated_bytes": peak,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "mean_step_reward": reward / transitions,
        "mean_ep_len_steps": transitions / max(dones, 1),
        "local_body_pos_err_cm": 100 * pos_sum / max(pos_count, 1),
        "fail_count": int(fails),
        "end_count": int(ends),
        "timeout_count": int(timeouts),
        **scalars,
      }
      manifest["metrics"].append(record)
      manifest["completed_updates"] = iteration + 1
      manifest["global_transitions"] = (iteration + 1) * global_envs * steps
      manifest["session_transitions"] = (iteration + 1 - start) * global_envs * steps
      assert writer is not None
      if (
        phase == TrainingPhase.PPO
        or args.profile
        or iteration < 5
        or (iteration + 1) % 10 == 0
      ):
        print(json.dumps(record), flush=True)
      for key, value in record.items():
        if isinstance(value, (int, float)):
          writer.add_scalar(key, value, iteration + 1)
      runner.current_learning_iteration = iteration + 1
      if staged:
        next_phase = training_phase(iteration + 1, iterations)
        if (
          phase == TrainingPhase.CALIBRATION
          and next_phase == TrainingPhase.MIXED_DAGGER
        ):
          runner.save(str(log_dir / "staged-calibrated.pt"))
        if phase == TrainingPhase.STUDENT_DAGGER and next_phase == TrainingPhase.PPO:
          runner.save(str(log_dir / "staged-dagger.pt"))
        if phase == TrainingPhase.PPO and iteration + 1 == iterations * 4 // 5:
          runner.save(str(log_dir / "staged-80pct.pt"))
      if (iteration + 1) % runner_cfg.save_interval == 0:
        runner.save(str(log_dir / f"model_{iteration + 1}.pt"))
      if (iteration + 1) % 25 == 0 or (iteration + 1) % runner_cfg.save_interval == 0:
        write_manifest(manifest_path, manifest)

  if world_size > 1:
    dist.all_reduce(exposure)
  if rank == 0:
    manifest["clip_exposure"] = dict(
      zip(
        ("transitions", "starts", "zero_starts", "failures", "ends", "timeouts"),
        exposure.cpu().tolist(),
        strict=True,
      )
    )
    runner.save(str(log_dir / "final.pt"))
    if manifest["deployment"]:
      export_actor(alg.core, log_dir / "actor.pt")
    write_manifest(manifest_path, manifest)
    assert writer is not None
    writer.close()
    print(f"Finished {log_dir}", flush=True)
  wrapped.close()
  if world_size > 1:
    dist.destroy_process_group()


def main() -> None:
  args = parse_args()
  stamp = os.environ.get("TORCHELASTIC_RUN_ID", str(os.environ.get("MASTER_PORT", "")))
  if int(os.environ.get("WORLD_SIZE", "1")) == 1:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
  log_dir = (
    Path(args.log_root).resolve() / f"{args.task}-{args.arm}-s{args.seed}-{stamp}"
  )
  if args.recipe == "reset-fit":
    run_reset_fit(args, log_dir)
  elif args.gpus > 1 and int(os.environ.get("WORLD_SIZE", "1")) == 1:
    torchrunx.Launcher(
      hostnames=["localhost"], workers_per_host=args.gpus, backend=None
    ).run(run, args, log_dir)
  else:
    run(args, log_dir)


if __name__ == "__main__":
  main()
