"""Train the registered nine-clip G1 tracking arms on a fixed global budget."""

import argparse
import hashlib
import json
import math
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
from mjlab.tasks.blind_tracking.events import (
  ENTRY_OFFSETS,
  SOURCES,
  JumpEntries,
  find_jumps,
)
from mjlab.tasks.blind_tracking.mdp import T0_PREVIEWS, motion, terminal_cause
from mjlab.tasks.blind_tracking.motion import (
  DEFAULT_MOTION_FILE,
  BlindTrackingMotionCfg,
  file_sha256,
  motion_digests,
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
from mjlab.tasks.blind_tracking.sources import (
  checkpoint_path,
  load_source,
  saved_option,
  saved_preview,
  source_manifest,
)
from mjlab.tasks.blind_tracking.staged import (
  BlindDagger,
  StagedTraining,
  TrainingPhase,
  blind_phase,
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
  parser.add_argument("--reset-refine", choices=("none", "bin-ridge"), default="none")
  parser.add_argument("--t0-preview", choices=tuple(T0_PREVIEWS), default="none")
  parser.add_argument("--seed", type=int)
  parser.add_argument("--budget", choices=("smoke", "pilot", "confirm"))
  parser.add_argument("--profile", action="store_true")
  parser.add_argument("--gpus", type=int, choices=(1, 2, 4), default=1)
  parser.add_argument("--motion-file", default=DEFAULT_MOTION_FILE)
  parser.add_argument("--log-root", default="logs/blind_tracking")
  parser.add_argument(
    "--sampler", choices=("uniform", "hard", "event-hard"), default="uniform"
  )
  parser.add_argument("--teacher")
  parser.add_argument("--parent", help="Same-scope reset-moe controller source")
  parser.add_argument("--blind-aux", action="store_true")
  parser.add_argument("--oracle", "--oracle-run")
  parser.add_argument(
    "--recipe",
    choices=("ppo", "oracle-dagger", "reset-fit", "blind-dagger"),
    default="ppo",
  )
  parser.add_argument("--graft", choices=("dual", "fifo", "selective", "odom"))
  parser.add_argument("--graft-from", help="Ungrafted controller checkpoint or run")
  parser.add_argument("--memory-coverage-slots", type=int, default=0)
  parser.add_argument("--odometer", help="Frozen state from fit_odometer.py")
  parser.add_argument("--resume")
  parser.add_argument("--extra-updates", type=int)
  parser.add_argument("--moe-stage", choices=("warm", "ppo", "anchor"))
  parser.add_argument("--entropy-coef", type=float)
  parser.add_argument("--init-action-std", type=float)
  parser.add_argument("--action-std-min", type=float)
  parser.add_argument("--action-std-max", type=float)
  parser.add_argument("--anchor-grad-target", type=float, default=0.20)
  parser.add_argument("--anchor-grad-cap", type=float, default=0.30)
  parser.add_argument("--anchor-decay-frac", type=float, default=0.80)
  parser.add_argument("--save-every", type=int)
  parser.add_argument("--stop-on-stall", action="store_true")
  parser.add_argument("--freeze-actor-normalizer", action="store_true")
  parser.add_argument("--actor-lr", type=float)
  parser.add_argument("--actor-lr-max", type=float)
  parser.add_argument("--actor-lr-end", type=float)
  parser.add_argument("--critic-lr", type=float)
  parser.add_argument("--ppo-kl-limit", type=float)
  parser.add_argument("--phase-jitter", choices=("none", "episode"), default="none")
  parser.add_argument("--future-include-nav", action="store_true")
  parser.add_argument("--aux-weight", type=float, default=0.1)
  parser.add_argument("--aux-grad-cap", action="store_true")
  parser.add_argument("--detach-explicit", action="store_true")
  parser.add_argument(
    "--staged-trunk-lr-scale",
    type=float,
    help="Scale the staged PPO trunk learning rate, or use zero to keep it frozen.",
  )
  parser.add_argument("--mini-batches", type=int, choices=(4, 8), default=4)
  parser.add_argument("--epochs", type=int)
  parser.add_argument("--global-envs", type=int)
  parser.add_argument("--steps", type=int)
  parser.add_argument("--iterations", type=int)
  args = parser.parse_args()
  if args.moe_stage:
    if (
      args.arm != "moe-t1"
      or args.recipe != "ppo"
      or args.phase_jitter != "none"
      or args.sampler != "uniform"
      or not args.resume
      or args.graft
      or args.staged_trunk_lr_scale is not None
      or args.iterations is not None
    ):
      parser.error(
        "--moe-stage requires --arm moe-t1 --recipe ppo --phase-jitter none "
        "--sampler uniform --resume PATH without graft or staged trunk scaling"
      )
    if (args.moe_stage == "anchor") != bool(args.teacher):
      parser.error("Only --moe-stage anchor requires and accepts --teacher")
    if args.moe_stage != "warm":
      args.stop_on_stall = True
      if (args.action_std_min or 0.12) >= (args.action_std_max or 0.30):
        parser.error("Action std minimum must be below maximum")
    if args.extra_updates is None:
      # Only an interrupted same-stage run has a budget to resume.
      manifest = checkpoint_path(args.resume).parent / "run_manifest.json"
      if not manifest.is_file():
        parser.error("Starting a new --moe-stage requires --extra-updates")
      previous = json.loads(manifest.read_text())
      if previous["options"].get("moe_stage") != args.moe_stage:
        parser.error("Starting a new --moe-stage requires --extra-updates")
      args.global_envs = previous["global_envs"]
      args.steps = previous["rollout_steps"]
      args.epochs = previous["epochs"]
      args.mini_batches = previous["minibatches"]
      if args.seed is None:
        args.seed = previous["seed"]
  if args.staged_trunk_lr_scale is None:
    args.staged_trunk_lr_scale = 0.1
  if args.entropy_coef is not None and not 0 <= args.entropy_coef < math.inf:
    parser.error("--entropy-coef must be finite and nonnegative")
  if not 0 < args.anchor_decay_frac <= 1:
    parser.error("--anchor-decay-frac must be in (0, 1]")
  if args.init_action_std is not None and args.moe_stage != "warm":
    parser.error("--init-action-std requires --moe-stage warm")
  if args.moe_stage not in ("ppo", "anchor") and (
    args.action_std_min is not None or args.action_std_max is not None
  ):
    parser.error("Action std bounds require --moe-stage ppo or anchor")
  if args.t0_preview != "none" and args.arm != "t0":
    parser.error("--t0-preview is exclusive to --arm t0")
  if args.actor_lr_end is not None and not (args.extra_updates or args.moe_stage):
    parser.error("--actor-lr-end requires --extra-updates")
  if args.extra_updates is not None and (
    not args.resume or args.iterations is not None or args.extra_updates < 1
  ):
    parser.error("positive --extra-updates requires --resume and excludes --iterations")
  if args.phase_jitter == "episode" and (
    args.recipe != "oracle-dagger" or args.arm != "moe-t1"
  ):
    parser.error("episode jitter requires --arm moe-t1 --recipe oracle-dagger")
  if any(
    v is not None and not 0 < v < math.inf
    for v in (
      args.actor_lr,
      args.critic_lr,
      args.actor_lr_max,
      args.actor_lr_end,
      args.ppo_kl_limit,
      args.init_action_std,
      args.action_std_min,
      args.action_std_max,
      args.anchor_grad_target,
      args.anchor_grad_cap,
      args.save_every,
    )
  ):
    parser.error(
      "Rates, KL limit, std, anchor gradients and save interval must be positive"
    )
  blind = args.recipe == "blind-dagger"
  memory = args.arm.startswith("mem-")
  if args.graft_from and (args.resume or not args.graft):
    parser.error("--graft-from requires --graft and excludes --resume")
  if args.graft and not (
    blind
    and args.arm in ("staged", "reset-moe", "blind", "phys-future")
    and (args.graft_from or args.resume)
  ):
    parser.error(
      "A graft needs blind-dagger, a frozen controller and --graft-from or --resume"
    )
  mode = args.arm.removeprefix("mem-") if memory else args.graft
  if args.memory_coverage_slots and (
    mode not in ("selective", "odom") or not 0 < args.memory_coverage_slots < 44
  ):
    parser.error("Use 1–43 coverage slots with selective or odom memory")
  if args.odometer and (mode != "odom" or args.resume):
    parser.error("--odometer initializes new odometry runs only")
  if args.blind_aux and (memory or args.arm in ("reset-moe", "staged")):
    parser.error("--blind-aux needs a trainable 512D recurrent feature")
  if args.graft and args.ppo_kl_limit and args.ppo_kl_limit > 0.02:
    parser.error("Memory grafts require a PPO KL limit of at most 0.02")
  if blind and (
    not (memory or args.graft or args.arm in ("blind", "phys-future", "reset-residual"))
    or not args.teacher
  ):
    parser.error("blind-dagger requires a supported student and T0 --teacher")
  if args.arm == "reset-residual" and not (blind and args.parent):
    parser.error("reset-residual requires --recipe blind-dagger and --parent")
  if args.parent and args.arm != "reset-residual":
    parser.error("--parent is the controller source for reset-residual only")
  if args.blind_aux and not blind:
    parser.error("--blind-aux is specific to blind-dagger")
  if blind and args.extra_updates:
    parser.error("blind-dagger phases use the total update budget")
  fitting = args.recipe == "reset-fit"
  if args.reset_refine != "none" and not fitting:
    parser.error("--reset-refine requires --arm reset-moe --recipe reset-fit")
  if args.seed is None:
    args.seed = 677 if fitting else 42
  if (args.arm == "reset-moe" and not args.graft) != fitting:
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
  if args.recipe == "oracle-dagger" and (
    args.arm not in ("spec-t1", "moe-t1") or args.teacher is None
  ):
    parser.error("oracle-dagger requires spec-t1 or moe-t1 and a T0 --teacher")
  if args.arm == "t0-latent" and args.teacher is None:
    parser.error("t0-latent requires a same-scope T0 --teacher")
  if args.sampler == "event-hard" and (args.task != FULL_TASK or fitting):
    parser.error("event-hard requires full simulator training")
  if args.sampler == "hard" and args.task != FULL_TASK:
    parser.error("hard starts are defined only for the full task")
  if (
    args.budget != "smoke"
    and not args.extra_updates
    and not args.moe_stage
    and any((args.global_envs, args.steps, args.iterations))
  ):
    parser.error("geometry and iteration overrides are available for smoke runs")
  return args


def geometry(args: argparse.Namespace) -> tuple[int, int, int, int]:
  full = args.task == FULL_TASK
  staged = args.arm == "staged" and not args.graft
  # Preserve 98,304 decisions per excerpt update with a longer staged sequence.
  blind = args.recipe == "blind-dagger"
  excerpt_steps = 48 if args.arm == "staged" or blind else 24
  standard = (2048, 192) if full else (98304 // excerpt_steps, excerpt_steps)
  if args.budget == "smoke":
    envs, steps = standard if args.profile else (64, 32 if full else excerpt_steps)
    return (
      args.global_envs or envs,
      args.steps or steps,
      args.iterations or (10 if blind else 5 if staged else 2),
      args.epochs or 1,
    )
  envs, steps = standard
  iterations = (625 if full else 2500) * (3 if args.budget == "confirm" else 1)
  if args.graft:
    iterations //= 5
  return args.global_envs or envs, args.steps or steps, iterations, args.epochs or 5


def write_manifest(path: Path, payload: dict) -> None:
  temp = path.with_suffix(".tmp")
  temp.write_text(json.dumps(payload, indent=2) + "\n")
  temp.replace(path)


def run_reset_fit(args: argparse.Namespace, log_dir: Path) -> None:
  configure_torch_backends(allow_tf32=False)
  device = "cuda:0"
  fingerprints = motion_digests(resolve_motion_file(args.motion_file))
  oracle, source = load_source(args.oracle, "moe-t1", args.task, device, fingerprints)
  options = BlindOptions(
    args.arm, args.task == FULL_TASK, reset_refine=args.reset_refine
  )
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


def rank_state(
  runner: BlindTrackingRunner, supervisor: StagedTraining | BlindDagger | None
) -> dict:
  alg = runner.blind_algorithm
  cmd = motion(alg.env.unwrapped)
  state: dict = {
    "actions": alg.action_rng.get_state(),
    "rsi": cmd.rng.get_state(),
    "jitter": cmd.jitter_rng.get_state(),
    "failure_ema": cmd.failure_ema.cpu(),
  }
  if cmd.events:
    state["events"] = cmd.events.state_dict()
  if isinstance(supervisor, BlindDagger):
    state["blind_dagger"] = supervisor.state_dict()
  elif supervisor:
    state["dagger"] = supervisor.rng.get_state()
    state["label_stats"] = {
      key: val.cpu() for key, val in supervisor.label_stats.state_dict().items()
    }
    if supervisor.jitter:
      state["phase"] = supervisor.jitter.state_dict()
  return state


def restore_rank_state(
  runner: BlindTrackingRunner,
  supervisor: StagedTraining | BlindDagger | None,
  state: dict,
) -> None:
  alg = runner.blind_algorithm
  cmd = motion(alg.env.unwrapped)
  alg.action_rng.set_state(state["actions"].cpu())
  cmd.rng.set_state(state["rsi"].cpu())
  cmd.jitter_rng.set_state(state["jitter"].cpu())
  cmd.failure_ema.copy_(state["failure_ema"])
  if cmd.events:
    cmd.events.load_state_dict(state["events"])
  if isinstance(supervisor, BlindDagger):
    supervisor.load_state_dict(state["blind_dagger"])
    supervisor.restart()
  elif supervisor:
    supervisor.rng.set_state(state["dagger"].cpu())
    supervisor.label_stats.load_state_dict(state["label_stats"])
    if supervisor.jitter:
      supervisor.jitter.load_state_dict(state["phase"])
      # Interrupted resumes restore RNG streams into freshly reset simulators.
      supervisor.jitter.reset(torch.ones_like(cmd.just_reset))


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
  # B and C deliberately share all streams, independently of critic warmup.
  stream = ""
  if args.moe_stage:
    stream = "warm/" if args.moe_stage == "warm" else "ppo/"
  seed = independent_seed(args.seed, rank, stream + "simulator")
  staged = args.arm == "staged" and args.graft is None
  if staged and (iterations < 5 or iterations % 5):
    raise ValueError("Staged training needs a positive multiple of five updates")
  blind = args.recipe == "blind-dagger"
  if blind and iterations < 10:
    raise ValueError("blind-dagger needs at least ten updates for its three stages")
  has_supervision = (
    blind
    or staged
    or args.recipe == "oracle-dagger"
    or args.arm == "t0-latent"
    or args.moe_stage == "anchor"
  )
  if args.arm == "t0" and args.resume and args.t0_preview == "none":
    args.t0_preview = saved_preview(args.resume)
  cfg = make_env_cfg(
    args.task,
    args.arm,
    motion_file=args.motion_file,
    sampler=args.sampler,
    teacher_geometry=has_supervision,
    t0_preview=saved_preview(args.teacher) if has_supervision else args.t0_preview,
  )
  cfg.scene.num_envs = global_envs // world_size
  cfg.seed = seed
  command = cast(BlindTrackingMotionCfg, cfg.commands["motion"])
  command.seed = independent_seed(args.seed, rank, stream + "rsi")
  fingerprints = motion_digests(command.motion_file)
  checkpoint = checkpoint_path(args.resume) if args.resume else None
  prior = (
    source_manifest(checkpoint, args.arm, args.task, fingerprints)
    if checkpoint
    else None
  )
  if prior and (
    prior["options"].get("graft") != args.graft
    or prior["options"].get("memory_coverage_slots", 0) != args.memory_coverage_slots
  ):
    raise ValueError("Strict resume cannot change graft or coverage")
  if prior and args.moe_stage:
    if prior["seed"] != args.seed:
      raise ValueError("MoE continuation must use the parent's seed")
    if (
      args.extra_updates
      and args.moe_stage == "warm"
      and (
        prior["cli"]["recipe"] != "oracle-dagger"
        or prior["cli"].get("phase_jitter", "none") != "none"
        or prior["cli"]["sampler"] != "uniform"
      )
    ):
      raise ValueError("Warmup needs a uniform zero-jitter MoE-T1 DAgger parent")
  memory = args.graft is not None or args.arm.startswith("mem-")
  reset_source = args.parent or args.graft_from
  reset_refine = "none"
  if prior:
    reset_refine = prior["options"].get("reset_refine", "none")
  elif reset_source:
    reset_refine = saved_option(reset_source, "reset_refine")
  options = BlindOptions(
    args.arm,
    args.task == FULL_TASK,
    args.future_include_nav,
    args.aux_weight,
    args.aux_grad_cap
    or (blind and (args.blind_aux or args.arm == "phys-future" or memory)),
    args.detach_explicit,
    args.graft,
    args.staged_trunk_lr_scale,
    actor_lr=args.actor_lr,
    actor_lr_max=args.actor_lr_max,
    actor_lr_end=args.actor_lr_end,
    t0_preview=args.t0_preview,
    critic_lr=args.critic_lr,
    ppo_kl_limit=args.ppo_kl_limit,
    freeze_actor_normalizer=args.freeze_actor_normalizer or args.graft is not None,
    memory_coverage_slots=args.memory_coverage_slots,
    reset_refine=reset_refine,
    freeze_odometer=bool(
      args.odometer or (prior and prior["options"].get("freeze_odometer"))
    ),
    blind_dagger=blind,
    blind_aux=args.blind_aux,
    moe_stage=args.moe_stage,
    moe_updates=(args.extra_updates or 0) if args.moe_stage else 0,
    entropy_coef=args.entropy_coef,
    init_action_std=args.init_action_std,
    action_std_min=args.action_std_min,
    action_std_max=args.action_std_max,
    anchor_grad_target=args.anchor_grad_target,
    anchor_grad_cap=args.anchor_grad_cap,
    anchor_decay_frac=args.anchor_decay_frac,
  )
  if prior and args.moe_stage and not args.extra_updates:
    options = BlindOptions(**prior["options"])
    iterations = prior["iterations"]
  origin = checkpoint or (checkpoint_path(args.graft_from) if args.graft_from else None)
  if origin is not None and args.arm in ("staged", "hier-time"):
    options.match_checkpoint_hierarchy(
      torch.load(origin, map_location="cpu", weights_only=True, mmap=True)
    )
  runner_cfg = make_runner_cfg(options)
  runner_cfg.seed = seed
  runner_cfg.num_steps_per_env = steps
  runner_cfg.max_iterations = iterations
  runner_cfg.algorithm.num_mini_batches = args.mini_batches
  runner_cfg.algorithm.num_learning_epochs = epochs
  if rank == 0:
    log_dir.mkdir(parents=True, exist_ok=True)

  env = ManagerBasedRlEnv(cfg, device=device)
  wrapped = RslRlVecEnvWrapper(env)
  runner = BlindTrackingRunner(wrapped, asdict(runner_cfg), str(log_dir), device)
  alg = runner.blind_algorithm
  alg.action_rng.manual_seed(independent_seed(args.seed, rank, stream + "actions"))
  sources = {}
  if args.odometer:
    alg.core.memory.odometer.load_state_dict(
      torch.load(args.odometer, map_location=device, weights_only=True)
    )
    sources["odometer"] = {
      "checkpoint": args.odometer,
      "sha256": file_sha256(Path(args.odometer)),
    }
  elif prior and "odometer" in prior:
    sources["odometer"] = prior["odometer"]
  supervisor = None
  oracle = None
  if args.moe_stage == "anchor":
    with torch.random.fork_rng(devices=[local_rank]):
      alg.anchor_teacher, sources["teacher"] = load_source(
        args.teacher, "t0", args.task, device, fingerprints
      )
    if sources["teacher"]["seed"] != args.seed:
      raise ValueError("MoE anchor needs the matching T0 seed")
    if (
      prior
      and not args.extra_updates
      and (prior["teacher"]["sha256"] != sources["teacher"]["sha256"])
    ):
      raise ValueError("Interrupted anchor resume changed T0")
  elif has_supervision:
    teacher, sources["teacher"] = load_source(
      args.teacher, "t0", args.task, device, fingerprints
    )
    if blind:
      sources["label_teacher"] = sources.pop("teacher")
      controller = None
      if args.graft:
        path = prior["controller_source"]["checkpoint"] if prior else args.graft_from
        controller, sources["controller_source"] = load_source(
          path, args.arm, args.task, device, fingerprints
        )
      elif args.parent:
        controller, sources["controller_source"] = load_source(
          args.parent, "reset-moe", args.task, device, fingerprints
        )
      sources["behavior_teacher"] = None if controller else sources["label_teacher"]
      supervisor = BlindDagger(
        alg,
        teacher,
        iterations,
        independent_seed(args.seed, rank, "episode-mix"),
        controller,
      )
    elif args.arm == "t0-latent":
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
        args.phase_jitter,
      )
  start = 0
  parent_cost = sources["controller_source"]["global_transitions"] if args.graft else 0
  motion_term = motion(env)
  resume_state = None
  if checkpoint is not None:
    assert prior is not None
    parent = prior
    if blind:
      if parent["iterations"] != iterations:
        raise ValueError("Resuming blind-dagger requires its original phase budget")
      for key in ("label_teacher", "controller_source"):
        if key in sources and parent[key]["sha256"] != sources[key]["sha256"]:
          raise ValueError(f"Resumed blind-dagger changed {key}")
    load_cfg = (
      None
      if not args.extra_updates
      else {
        "actor": True,
        "critic": True,
        "optimizer": False,
        "iteration": True,
      }
    )
    info = (
      runner.load(str(checkpoint), load_cfg=load_cfg, strict=True, map_location=device)
      or {}
    )
    start = alg.completed_updates
    parent_cost = info.get(
      "global_transitions", start * parent["global_envs"] * parent["rollout_steps"]
    )
    sources["parent"] = {
      "checkpoint": str(checkpoint.resolve()),
      "sha256": file_sha256(checkpoint),
      "global_transitions": parent_cost,
      "completed_updates": start,
    }
    if args.extra_updates:
      iterations = start + args.extra_updates
      if args.moe_stage == "warm":
        alg.warm_stage_meta.update(sources["parent"])
      elif not args.moe_stage:
        alg.start_lr_decay(args.extra_updates)
      env.common_step_counter = 0
    elif load_cfg is None and "ranks" in info:
      if len(info["ranks"]) != world_size:
        raise ValueError("Interrupted resume needs the original number of ranks")
      resume_state = info["ranks"][rank]
  if start >= iterations:
    raise ValueError(
      "Resume checkpoint already meets the requested total update budget"
    )
  if oracle is not None and training_phase(start - 1, iterations) != TrainingPhase.PPO:
    alg.core.load_moe_controller(oracle.core)
  if world_size > 1:
    alg.broadcast_parameters()
  alg.train_mode()
  if resume_state is not None:
    restore_rank_state(runner, supervisor, resume_state)
    obs, _ = wrapped.reset()
  else:
    obs = wrapped.get_observations()

  def save(name: str, *, dagger_stage: bool = False) -> None:
    # All ranks participate, including when only rank zero writes the file.
    local = rank_state(runner, supervisor)
    ranks = [local] * world_size
    if world_size > 1:
      dist.all_gather_object(ranks, local)
    if rank == 0:
      runner.current_learning_iteration = alg.completed_updates
      cost = parent_cost + (alg.completed_updates - start) * global_envs * steps
      infos = {"ranks": ranks, "global_transitions": cost}
      if dagger_stage:
        runner.save_dagger_stage(log_dir / name, infos)
      elif args.moe_stage:
        runner.save_atomic(log_dir / name, infos)
      else:
        runner.save(str(log_dir / name), infos)

  if args.extra_updates:
    save("extra_0.pt")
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
    "global_transitions": parent_cost,
    "session_transitions": 0,
    "metrics": [],
  }
  manifest_path = log_dir / "run_manifest.json"
  if args.moe_stage:
    manifest["stage_start"] = alg.moe_start
    manifest["trainable_actor_parameters"] = sum(
      p.numel() for p in alg.actor_parameters if p.requires_grad
    )
    for key in ("reference", "actor"):
      manifest[f"initial_{key}_sha256"] = hashlib.sha256(
        obs[key].cpu().numpy().tobytes()
      ).hexdigest()
  writer = SummaryWriter(log_dir) if rank == 0 else None
  if rank == 0:
    write_manifest(manifest_path, manifest)
    print(f"Run directory {log_dir}", flush=True)
  exposure = torch.zeros(6, 9, device=device, dtype=torch.long)
  offsets = torch.tensor(ENTRY_OFFSETS[1:], device=device)
  visits = torch.zeros((9, 3), device=device, dtype=torch.long)
  milestones = None
  start_sources = torch.empty((steps, env.num_envs), device=device, dtype=torch.long)
  if options.full and (
    args.extra_updates or args.moe_stage or motion_term.events is not None
  ):
    milestones = JumpEntries(find_jumps(motion_term.library), motion_term.slice_lengths)
    manifest["jump_entry_offsets"] = ENTRY_OFFSETS
  last_phase = None
  torch.cuda.reset_peak_memory_stats()
  for iteration in range(start, iterations):
    if isinstance(supervisor, BlindDagger):
      phase = blind_phase(iteration, iterations, supervisor.residual, supervisor.graft)
      probability = supervisor.probability(iteration)
    elif staged:
      phase = training_phase(iteration, iterations)
      probability = oracle_probability(phase, iteration, iterations)
    else:
      phase = (
        TrainingPhase.STUDENT_DAGGER
        if args.recipe == "oracle-dagger"
        else TrainingPhase.PPO
      )
      probability = 0.0
    if phase != last_phase:
      if isinstance(supervisor, BlindDagger) and phase in (
        TrainingPhase.STUDENT_DAGGER,
        TrainingPhase.PPO,
      ):
        if phase == TrainingPhase.PPO and not alg.staged_ppo_started:
          alg.begin_staged_ppo()
        supervisor.restart()
        obs, _ = wrapped.reset()
      if staged:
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
    if args.moe_stage != "warm":
      alg.apply_lr_ceiling()
    rollout_std = float(alg.blind_actor.distribution.std_param.detach().mean())
    initial_lr = alg.learning_rate
    t0 = time.perf_counter()
    rollout_exposure = torch.zeros_like(exposure)
    position_stats = torch.zeros(2, device=device, dtype=torch.float64)
    with torch.no_grad():
      for step in range(steps):
        actions = rollout_action(alg, supervisor, phase, obs, probability)
        clip, frame, _, age = obs["aux_targets", "indices"].unbind(-1)
        if milestones is not None:
          start_sources[step].copy_(motion_term.start_source)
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
        if milestones is not None:
          reached = (age[:, None] >= offsets) & (cause[:, None] != 1)
          at_marker = milestones.lookup[clip, frame, 1:] != 0
          visits.index_add_(0, clip, (at_marker & reached).long())
        position_error = motion_term.last_step_body_pos_error
        finite = position_error.isfinite()
        position_stats[0] += torch.where(finite, position_error, 0.0).sum()
        position_stats[1] += finite.sum()
      if (
        phase == TrainingPhase.PPO
        or (staged and phase == TrainingPhase.STUDENT_DAGGER)
        or (isinstance(supervisor, BlindDagger) and supervisor.warm_critic())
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
      if (
        isinstance(supervisor, BlindDagger)
        and supervisor.graft
        and phase == TrainingPhase.CALIBRATION
      ):
        scalars["g1_parent_max_error"] = supervisor.check_graft()
    if "bank_valid" in alg.rollout_state:
      scalars["full_bank_rows_at_start"] = int(
        alg.rollout_state["bank_valid"].all(-1).sum()
      )
    torch.cuda.synchronize()
    learning = time.perf_counter() - t1
    sampler_stats: dict = {}
    if motion_term.events is not None:
      events = motion_term.events
      counts = events.sources.clone()
      redirects = events.chain_draws.clone()
      fills = [torch.empty_like(events.count) for _ in range(world_size)]
      if world_size > 1:
        dist.all_reduce(counts)
        dist.all_reduce(redirects)
        dist.all_gather(fills, events.count)
      else:
        fills = [events.count]
      sampler_stats = {
        "ring_fill_by_rank": torch.stack(fills).tolist(),
        "chain_redirects": redirects.tolist(),
      }
      for label, group in zip(("requested", "realized"), counts, strict=True):
        sampler_stats[f"{label}_by_clip"] = group.tolist()
        fractions = group.sum(0) / group.sum().clamp_min(1)
        for key, fraction in zip(SOURCES, fractions.tolist(), strict=True):
          sampler_stats[f"{label}_{key}"] = fraction
    if milestones is not None:
      clips, frames, _, _ = alg.data["aux_targets", "indices"].unbind(-1)
      entries = milestones.count(clips, frames, start_sources)
      if world_size > 1:
        dist.all_reduce(entries)
      if rank == 0:
        sampler_stats["jump_entries"] = milestones.records(entries)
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
        "actor_lr_ceiling": alg.actor_lr_max,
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
        **sampler_stats,
      }
      if args.moe_stage:
        record.update(
          stage_update=iteration + 1 - alg.moe_start,
          rollout_fail_rate=fails / transitions,
          rollout_body_pos_error=pos_sum / max(pos_count, 1),
        )
        if args.moe_stage == "anchor":
          manifest["label_stats_source"] = alg.label_stats_source
      manifest["metrics"].append(record)
      manifest["completed_updates"] = iteration + 1
      manifest["global_transitions"] = (
        parent_cost + (iteration + 1 - start) * transitions
      )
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
    if isinstance(supervisor, BlindDagger):
      next_phase = blind_phase(
        iteration + 1, iterations, supervisor.residual, supervisor.graft
      )
      if phase != next_phase:
        name = (
          "pre_ppo" if next_phase == TrainingPhase.PPO else f"dagger_{iteration + 1}"
        )
        if supervisor.graft and phase == TrainingPhase.CALIBRATION:
          name = "g1"
        save(f"{name}.pt", dagger_stage=True)
        if rank == 0:
          write_manifest(manifest_path, manifest)
    if staged:
      next_phase = training_phase(iteration + 1, iterations)
      if (
        phase == TrainingPhase.CALIBRATION and next_phase == TrainingPhase.MIXED_DAGGER
      ):
        save("staged-calibrated.pt")
      if phase == TrainingPhase.STUDENT_DAGGER and next_phase == TrainingPhase.PPO:
        save("staged-dagger.pt")
      if phase == TrainingPhase.PPO and iteration + 1 == iterations * 4 // 5:
        save("staged-80pct.pt")
    if args.moe_stage:
      step = iteration + 1 - alg.moe_start
      milestone = args.moe_stage != "warm" and step in (
        25,
        50,
        100,
        125,
        150,
        200,
        options.moe_updates,
      )
      if milestone or (args.save_every and step % args.save_every == 0):
        prefix = "warm" if args.moe_stage == "warm" else "ppo"
        save(f"{prefix}_{step}.pt")
        if rank == 0:
          write_manifest(manifest_path, manifest)
    elif args.extra_updates and iteration + 1 - start in (
      args.extra_updates // 2,
      args.extra_updates,
    ):
      save(f"extra_{iteration + 1 - start}.pt")
    elif (iteration + 1) % (args.save_every or runner_cfg.save_interval) == 0:
      save(f"model_{iteration + 1}.pt")
    if rank == 0 and (
      (iteration + 1) % 25 == 0 or (iteration + 1) % runner_cfg.save_interval == 0
    ):
      write_manifest(manifest_path, manifest)
    if args.stop_on_stall and scalars.get("learning_gate_failed"):
      manifest["learning_gate_failed"] = 1
      break

  if world_size > 1:
    dist.all_reduce(exposure)
  if milestones is not None:
    if world_size > 1:
      dist.all_reduce(visits)
    manifest["jump_survival_by_clip"] = {
      str(lag): count
      for lag, count in zip((0, 30, 100), visits.T.tolist(), strict=True)
    }
  save("warm.pt" if args.moe_stage == "warm" else "final.pt")
  if rank == 0:
    if args.moe_stage == "warm":
      (log_dir / "final.pt").symlink_to("warm.pt")
      manifest["warm_sha256"] = file_sha256(log_dir / "warm.pt")
    manifest["clip_exposure"] = dict(
      zip(
        ("transitions", "starts", "zero_starts", "failures", "ends", "timeouts"),
        exposure.cpu().tolist(),
        strict=True,
      )
    )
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
