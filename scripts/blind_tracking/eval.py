"""Evaluate nine-clip checkpoints against frozen frame-zero and RSI trials."""

import argparse
import csv
import hashlib
import json
import tempfile
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import EventTermCfg
from mjlab.tasks.blind_tracking import mdp
from mjlab.tasks.blind_tracking.bayes import BayesEmission
from mjlab.tasks.blind_tracking.env_cfg import TASKS, make_env_cfg
from mjlab.tasks.blind_tracking.evaluation import (
  SUITE_VERSION,
  MotionDiagnostics,
  Trial,
  apply_noise,
  clip_direction,
  common_prefix,
  counter_uniform,
  draw_key,
  isolated_export_check,
  keyed_startup_dr,
  make_draws,
)
from mjlab.tasks.blind_tracking.motion import motion_digests, validate_motions
from mjlab.tasks.blind_tracking.odometry import relative_pose, wrap
from mjlab.tasks.blind_tracking.policy import ORACLES, export_actor
from mjlab.tasks.blind_tracking.rl import BlindActor, BlindOptions
from mjlab.tasks.blind_tracking.targets import AuxiliaryHeads
from mjlab.utils.torch import configure_torch_backends

INTERVENTIONS = (
  "none",
  "true-id",
  "true-phase",
  "true-both",
  "zero-residual",
  "zero-graft",
  "recent-only",
  "zero-age",
  "zero-odom",
  "bayes",
  "phase-shift",
  "wrong-id",
)
PUSH_STEP = 100
LOCALIZATION_STEPS = (0, 10, 50, 99, 100, 101, 150, 250)


def parse_args():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("task", choices=TASKS)
  parser.add_argument("--run", type=Path, required=True)
  parser.add_argument(
    "--checkpoint",
    default="final",
    help="Checkpoint stem in the run, e.g. pre_ppo for the saved DAgger actor",
  )
  parser.add_argument("--motion-diagnostics", action="store_true")
  parser.add_argument("--suite", choices=("dev", "fresh"), default="dev")
  parser.add_argument("--draws", type=Path)
  parser.add_argument("--intervention", choices=INTERVENTIONS, default="none")
  parser.add_argument("--offset-frames", type=int, default=0)
  parser.add_argument("--quick", action="store_true")
  parser.add_argument("--motion-file")
  parser.add_argument("--compare-run", type=Path)
  parser.add_argument(
    "--reexport-actor",
    action="store_true",
    help="Rebuild the run's blind actor.pt from final.pt before evaluation.",
  )
  return parser.parse_args()


def push_event(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
  del env_ids
  if env.common_step_counter == PUSH_STEP:
    robot = env.scene["robot"]
    velocity = robot.data.root_com_vel_w.clone()
    velocity += velocity.new_tensor((0.70, 0.35, 0, 0.40, 0.30, 0))
    robot.write_root_com_velocity_to_sim(velocity)


def make_eval_env(args, arm, path, trials: list[Trial], seed: int, t0_preview="none"):
  condition = trials[0].condition
  noisy = condition in ("F1", "F2", "RSI Noisy+DR+Jitter", "RSI 2s Push")
  jitter = condition in ("F2", "RSI Noisy+DR+Jitter", "RSI 2s Push")
  keys = tuple(
    draw_key(seed, trial.clip, trial.family, trial.repeat) for trial in trials
  )
  cfg = make_env_cfg(
    args.task,
    arm,
    play=True,
    noise=False,
    dr=False,
    jitter=jitter,
    motion_file=path,
    t0_preview=t0_preview,
  )
  cfg.auto_reset = False
  cfg.scene.num_envs = len(trials)
  # The evaluator reads the terminal physics state directly.
  cfg.observations.pop("critic")
  if noisy:
    cfg.events["keyed_dr"] = EventTermCfg(
      func=keyed_startup_dr,
      mode="startup",
      params={"keys": keys},
    )
  if condition == "RSI 2s Push":
    cfg.events["push"] = EventTermCfg(func=push_event, mode="step")
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  cmd = mdp.motion(env)
  cmd.forced_clips[:] = torch.tensor(
    [trial.clip for trial in trials], device=env.device
  )
  cmd.forced_frames[:] = torch.tensor(
    [trial.start for trial in trials], device=env.device
  )
  cmd.neutral_reset = condition == "Neutral-Reset"
  key = torch.tensor(keys, device=env.device)
  cmd.reset_jitter = 2 * counter_uniform(key, 0, 600, 41) - 1
  return env, cmd, key, noisy


def localization(core, aux, hidden, state, last_frame):
  arm = core.arm
  if arm in ("reset-moe", "reset-residual"):
    return state["clip"], state["frame"]
  if arm in ("explicit", "hybrid"):
    clip, phase = core.coordinates(hidden)
    return clip.argmax(-1), phase.squeeze(-1) * last_frame
  if arm == "staged":
    if "route_clip" in state:
      return state["route_clip"], state["frame"]
    logits = state["belief"] + 2 * core.belief_update(hidden).tanh()
    return logits.argmax(-1), state["frame"]
  if arm == "hier-time":
    clip = aux.hierarchy.clip(hidden).argmax(-1)
    return clip, aux.hierarchy.decode(hidden, clip)
  if arm in ("clip-head", "clip-phase", "phase-head"):
    clip = aux.clip(hidden).argmax(-1) if arm != "phase-head" else None
    if arm == "clip-head":
      return clip, None
    bins, offset = aux.phase(hidden).chunk(2, dim=-1)
    index = bins.argmax(-1, keepdim=True)
    phase = (index + offset.gather(-1, index).sigmoid()).squeeze(-1) / 256
    return clip, phase * last_frame
  return None, None


def diagnostics(state, env, alive, time, snapshots, bank, clip, frame, end):
  if "odom_pose" in state:
    cmd = mdp.motion(env)
    root = cmd.robot_body_pos_w[:, 0, :2]
    q = cmd.robot_body_quat_w[:, 0]
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2 * (x * y + w * z), 1 - 2 * (y.square() + z.square()))
    snapshots.append((state["odom_pose"], torch.cat((root, yaw[:, None]), -1), alive))
  if "bank_ticks" in state and time % 50 == 0:
    ages = state["slow_age"][:, None] // 5 - state["bank_ticks"]
    valid = state["bank_valid"] & alive[:, None]
    time_bin = (30 * frame // end).clamp_max(29)
    rows = (clip[:, None] * 30 + time_bin[:, None]) * 64 + (ages // 10).clamp(0, 63)
    bank.scatter_add_(0, rows[valid], torch.ones_like(rows[valid]))


def odom_summary(snapshots):
  if not snapshots:
    return None
  predicted, actual, valid = (
    torch.stack(values) for values in zip(*snapshots, strict=True)
  )
  results = {}
  for sec in (1, 5, 15, 30, 40, 60):
    lag = 50 * sec
    if lag < len(predicted):
      diff = relative_pose(predicted[:-lag], predicted[lag:]) - relative_pose(
        actual[:-lag], actual[lag:]
      )
      keep = valid[lag:]
      results[str(sec)] = {
        "pair_count": int(keep.sum()),
        "sum_xy_m": float(diff[..., :2].norm(dim=-1)[keep].sum()),
        "sum_yaw_rad": float(wrap(diff[..., 2]).abs()[keep].sum()),
      }
  index = (valid.long().sum(0) - 1).clamp_min(0)
  rows = torch.arange(valid.shape[1], device=valid.device)
  final = relative_pose(predicted[0], predicted[index, rows]) - relative_pose(
    actual[0], actual[index, rows]
  )
  return {
    "rpe": results,
    "fde_m": final[:, :2].norm(dim=-1).cpu().tolist(),
    "fde_rad": wrap(final[:, 2]).abs().cpu().tolist(),
  }


@torch.no_grad()
def simulate(args, model, aux, export, path, trials, seed, bayes=None):
  env, cmd, keys, noisy = make_eval_env(
    args, model.core.arm, path, trials, seed, model.core.t0_preview
  )
  initial, _ = env.reset()
  obs = TensorDict(initial, batch_size=[env.num_envs])
  device = torch.device(env.device)
  core = model.core
  state = core.initial(obs["actor"])
  export_state = export.init_state(env.num_envs, device) if export is not None else None
  clip, start, final = (
    cmd.clip_ids.clone(),
    cmd.time_steps.clone(),
    cmd.last_frames.clone(),
  )
  remaining = final - start
  rsi = trials[0].condition.startswith("RSI")
  horizon = 32 if args.quick else (750 if rsi else int(remaining.max()))
  movement = MotionDiagnostics(cmd, horizon) if args.motion_diagnostics else None
  alive = torch.ones_like(clip, dtype=torch.bool)
  ended_at = torch.zeros_like(clip)
  outcome = torch.zeros_like(clip)
  exposed = torch.zeros_like(alive)
  samples = torch.zeros_like(clip)
  scored_frame = start.clone()
  pos_errors = torch.zeros((env.num_envs, horizon), device=device)
  rot_errors = torch.zeros_like(pos_errors)
  confusions = []
  graft_samples = []
  snapshots = []
  slot_counts = torch.zeros(9 * 30 * 64, device=device, dtype=torch.long)
  bayes_state = bayes.initial(obs["actor"]) if bayes is not None else None
  for step in range(horizon):
    x = obs["actor"]
    if noisy:
      x = apply_noise(x, keys, step)
    selected = args.intervention
    ref = mdp.coordinates(env) if selected != "none" else model.reference(obs)
    if core.arm == "t0":
      ref = model.reference(obs)
    if export_state is None:
      prop, hidden, stage, state, _ = core.observe(x, state, intervention=selected)
      if bayes is not None:
        assert bayes_state is not None
        stage, bayes_state = bayes.step(
          core.normalizer(x), hidden, core.hierarchy, bayes_state
        )
      action, _, _ = core.action_features(
        prop,
        hidden,
        ref,
        stage,
        intervention=selected,
        offset=args.offset_frames,
        reset_conf=state.get("reset_conf"),
        slow=state.get("slow_readout"),
      )
    else:
      action, export_state = export.step(x, export_state)
      state = export_state
      hidden = state.get("h", x[:, :0])
    if step in LOCALIZATION_STEPS:
      graft_delta = None
      if core.graft:
        graft_delta = core.motor_graft(state["slow_readout"], core.normalizer(x)).norm(
          dim=-1
        )
        if selected == "zero-graft":
          graft_delta.zero_()
        # Blind GRU parents have no discrete route. Report the motor change
        # on the same live diagnostic decisions for every graft.
        graft_samples.append(torch.where(alive, graft_delta, torch.nan))
      if bayes_state is not None:
        predicted_id, predicted_frame = bayes_state["clip"], bayes_state["frame"]
      else:
        predicted_id, predicted_frame = localization(core, aux, hidden, state, final)
      if predicted_id is not None:
        error = (
          None if predicted_frame is None else (predicted_frame - cmd.time_steps).abs()
        )
        for row in alive.nonzero().flatten().cpu().tolist():
          confusions.append(
            {
              "step": step,
              "clip": int(clip[row]),
              "repeat": trials[row].repeat,
              "start": trials[row].start,
              "predicted": int(predicted_id[row]),
              "graft_delta_l2": float(graft_delta[row])
              if graft_delta is not None
              else None,
              "error_frames": None if error is None else float(error[row]),
            }
          )
    diagnostics(
      state, env, alive, step, snapshots, slot_counts, clip, cmd.time_steps, final
    )

    next_obs, _, terminated, truncated, _ = env.step(action)
    terms = env.termination_manager
    failures = terms.get_term("tracking_failed") | terms.get_term("nonfinite")
    causes = mdp.terminal_cause(failures, terms.get_term("motion_end"), truncated)
    error = cmd.errors(cmd.time_steps)
    pos = error["body_pos"].mean(-1)
    rot = error["body_rot"].mean(-1)
    finite = alive & pos.isfinite() & rot.isfinite() & ~terms.get_term("nonfinite")
    if movement is not None:
      movement.record(step, finite)
    pos_errors[:, step] = torch.where(finite, pos, 0.0)
    rot_errors[:, step] = torch.where(finite, rot, 0.0)
    samples += finite
    scored_frame = torch.where(finite, cmd.time_steps, scored_frame)
    outcome = torch.where(alive & (causes != 0), causes, outcome)
    ended_at += alive
    alive = alive & (causes == 0)
    if step + 1 == PUSH_STEP and trials[0].condition == "RSI 2s Push":
      exposed = alive.clone()
    if not alive.any():
      break
    done = (terminated | truncated).nonzero().flatten()
    if done.numel():
      # Reset inactive simulator rows to keep stepping the surviving logical trials.
      next_obs, _ = env.reset(env_ids=done)
    obs = TensorDict(next_obs, batch_size=[env.num_envs])
  outcome = torch.where(outcome == 0, 3, outcome)
  env.close()
  scores = (
    torch.stack(
      (
        outcome.float(),
        ended_at.float(),
        samples.float(),
        scored_frame.float(),
        (scored_frame - start) / remaining,
        pos_errors.sum(-1) / samples.clamp_min(1),
        rot_errors.sum(-1) / samples.clamp_min(1),
        exposed.float(),
        samples / remaining,
      ),
      -1,
    )
    .cpu()
    .tolist()
  )
  odom = odom_summary(snapshots)
  graft_norms = (
    torch.stack(graft_samples).nanmean(0).tolist() if graft_samples else None
  )
  motion_rows = movement.rows() if movement is not None else None
  rows = []
  for index, (trial, score) in enumerate(zip(trials, scores, strict=True)):
    code, elapsed, count, last, progress, pos, rot, pushed, coverage = score
    rows.append(
      {
        **trial.__dict__,
        **(motion_rows[index] if motion_rows else {}),
        **({"graft_mean_delta_l2": graft_norms[index]} if graft_norms else {}),
        "outcome": ("", "fail", "end", "horizon")[int(code)],
        "elapsed_steps": int(elapsed),
        "samples": int(count),
        "final_frame": int(last),
        "progress": progress,
        "coverage": coverage,
        "mean_pos_m": pos if count else None,
        "mean_rot_rad": rot if count else None,
        "push_exposed": bool(pushed),
        "survived_2s_post_push": elapsed >= 200 and (code != 1 or elapsed > 200),
        "survived_8s_post_push": elapsed >= 500 and (code != 1 or elapsed > 500),
        "odom_fde_m": None if odom is None else odom["fde_m"][index],
        "odom_fde_rad": None if odom is None else odom["fde_rad"][index],
      }
    )
  return (
    rows,
    confusions,
    odom,
    slot_counts.reshape(9, 30, 64).cpu(),
    pos_errors.cpu(),
    rot_errors.cpu(),
  )


def summarize(rows, names):
  grouped = defaultdict(list)
  for row in rows:
    grouped[(row["condition"], row["clip"])].append(row)
  results = []
  for (condition, clip), group in sorted(grouped.items()):
    n = len(group)
    den = sum(row["samples"] for row in group)
    entry = {
      "condition": condition,
      "clip": clip,
      "name": names[clip],
      "trials": n,
      "direction": clip_direction(names[clip]),
      "performer": names[clip].split("_")[-1],
      "mean_progress": sum(row["progress"] for row in group) / n,
      "mean_coverage": sum(row["coverage"] for row in group) / n,
      "samples": den,
      "mean_pos_m": sum((row["mean_pos_m"] or 0) * row["samples"] for row in group)
      / max(1, den),
      "mean_rot_rad": sum((row["mean_rot_rad"] or 0) * row["samples"] for row in group)
      / max(1, den),
      "joint_pass": sum(
        row["outcome"] == "end" and (row["mean_pos_m"] or float("inf")) < 0.04
        for row in group
      ),
    }
    for name in ("fail", "end", "horizon"):
      entry[name] = sum(row["outcome"] == name for row in group)
    if condition == "RSI 2s Push":
      at_risk = sum(row["push_exposed"] for row in group)
      entry["push_exposed"] = at_risk
      for seconds in (2, 8):
        count = sum(
          row["push_exposed"] and row[f"survived_{seconds}s_post_push"] for row in group
        )
        entry[f"survival_{seconds}s_from_reset"] = count / n
        entry[f"survival_{seconds}s_conditional"] = count / at_risk if at_risk else None
    results.append(entry)
  return results


def write_csv(path: Path, rows: list[dict]) -> None:
  fields = list(dict.fromkeys(key for row in rows for key in row))
  with path.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)


def timing_summary(records):
  grouped = defaultdict(list)
  for row in records:
    grouped[(row["condition"], row["step"])].append(row)
  timing = []
  for (condition, step), values in sorted(grouped.items()):
    errors = [
      row["error_frames"]
      for row in values
      if row["clip"] == row["predicted"] and row["error_frames"] is not None
    ]
    correct = sum(row["clip"] == row["predicted"] for row in values)
    has_timing = any(row["error_frames"] is not None for row in values)
    timing.append(
      {
        "condition": condition,
        "step": step,
        "surviving": len(values),
        "clip_accuracy": correct / len(values),
        "timing_samples": len(errors),
        "conditional_frame_mae": float(np.mean(errors)) if errors else None,
        "conditional_frame_median": float(np.median(errors)) if errors else None,
        "conditional_frame_p95": float(np.quantile(errors, 0.95)) if errors else None,
        "exact_frame_and_correct_id": (
          errors.count(0) / len(values) if has_timing else None
        ),
        "within_five_frames_and_correct_id": (
          sum(error <= 5 for error in errors) / len(values) if has_timing else None
        ),
      }
    )
  return timing


def macro_summary(clips):
  groups = defaultdict(list)
  for row in clips:
    groups[row["condition"]].append(row)
  return {
    condition: {
      "mean_clip_progress": float(np.mean([row["mean_progress"] for row in rows])),
      "worst_clip_progress": min(row["mean_progress"] for row in rows),
      "mean_clip_local_error_m": float(np.mean([row["mean_pos_m"] for row in rows])),
      "max_clip_local_error_m": max(row["mean_pos_m"] for row in rows),
      "completed": sum(row["end"] for row in rows),
      "joint_pass": sum(row["joint_pass"] for row in rows),
    }
    for condition, rows in sorted(groups.items())
  }


def main() -> None:
  args = parse_args()
  configure_torch_backends(allow_tf32=False)
  run = json.loads((args.run / "run_manifest.json").read_text())
  if args.task != run["task"]:
    raise ValueError("Task does not match the checkpoint manifest")
  motion_file = args.motion_file or run["motion"]["path"]
  source = motion_digests(motion_file)
  validate_motions(source, run["motion"])
  checkpoint = torch.load(args.run / f"{args.checkpoint}.pt", weights_only=True)
  options = BlindOptions(**run["options"])
  options.validate_preview(checkpoint)
  options.match_checkpoint_hierarchy(checkpoint)
  model = BlindActor(options).cuda().eval()
  model.load_state_dict(checkpoint["actor_state_dict"])
  core = model.core
  aux = (
    AuxiliaryHeads(
      core.arm,
      core.seconds,
      40 if core.include_nav else 36,
      core.memory_mode is not None,
      hierarchy_nonlinear=options.hierarchy_nonlinear,
      blind_aux=options.blind_aux,
    )
    .cuda()
    .eval()
  )
  aux_state = checkpoint["aux_state_dict"]
  if aux.memory and "macro.weight" not in aux_state:
    # Historical eval checkpoints predate the training-only macro head.
    aux_state = {
      **aux_state,
      **{k: v for k, v in aux.state_dict().items() if k.startswith("macro.")},
    }
  aux.load_state_dict(aux_state)
  shift = f"{args.offset_frames:+d}" if args.intervention == "phase-shift" else ""
  tag = "" if args.checkpoint == "final" else f"-{args.checkpoint}"
  out = args.run / (
    f"eval-{args.suite}-{args.intervention}{shift}{tag}{'-quick' if args.quick else ''}"
  )
  out.mkdir(parents=True, exist_ok=True)
  export = None
  if core.arm not in ORACLES:
    actor_path = args.run / (f"{args.checkpoint}_actor.pt" if tag else "actor.pt")
    if args.reexport_actor:
      with tempfile.TemporaryDirectory(dir=args.run) as folder:
        rebuilt = Path(folder) / actor_path.name
        export_actor(core, rebuilt)
        isolated_export_check(rebuilt)
        rebuilt.replace(actor_path)
    else:
      isolated_export_check(actor_path)
    if args.intervention == "none":
      export = torch.jit.load(str(actor_path), map_location="cuda:0").eval()
      # The evaluator adapter supplies only the whitelist tensor.
      probe = torch.zeros(2, 93, device="cuda:0")
      state = export.init_state(2, probe.device)
      requested = {"actor": probe, "critic": torch.zeros(2, 3281, device=probe.device)}
      poisoned = {
        "actor": probe,
        "critic": torch.full_like(requested["critic"], torch.nan),
      }
      action, updated = export.step(requested["actor"], state)
      check, changed = export.step(poisoned["actor"], state)
      assert torch.equal(action, check) and all(
        torch.equal(updated[k], changed[k]) for k in updated
      )
  bayes = None
  if args.intervention == "bayes":
    if core.arm != "staged" or checkpoint.get("bayes") is None:
      raise ValueError("The Bayes diagnostic requires a staged emission checkpoint")
    bayes = BayesEmission(core.seconds).cuda().eval()
    bayes.load_state_dict(checkpoint["bayes"])

  lengths = [1500] * 9 if not core.full else run["clip_lengths"]
  draws_path = args.draws or (out / "draws.json")
  if draws_path.is_file():
    draws = json.loads(draws_path.read_text())
  else:
    draws = make_draws(args.suite, lengths, args.quick)
    draws_path.parent.mkdir(parents=True, exist_ok=True)
    draws_path.write_text(json.dumps(draws, indent=2) + "\n")
  if (draws["version"], draws["suite"], draws["lengths"], draws["quick"]) != (
    SUITE_VERSION,
    args.suite,
    lengths,
    args.quick,
  ):
    raise ValueError("Draw manifest has a different scope, suite, or protocol")
  trials = sorted(
    (Trial(**trial) for trial in draws["trials"]), key=lambda t: t.condition
  )
  rows, attribution, rpe = [], [], []
  heatmap = torch.zeros(9, 30, 64, dtype=torch.long)
  curves = {}
  for condition, group in groupby(trials, key=lambda t: t.condition):
    batch = list(group)
    for begin in range(0, len(batch), 256):
      result = simulate(
        args,
        model,
        aux,
        export,
        motion_file,
        batch[begin : begin + 256],
        draws["seed"],
        bayes,
      )
      table, confusion, odom, bank, pos_curve, rot_curve = result
      rows.extend(table)
      attribution.extend({"condition": condition, **item} for item in confusion)
      if odom is not None:
        rpe.append({"condition": condition, **odom["rpe"]})
      heatmap += bank
      curves[f"{condition}:{begin}:pos"] = pos_curve.numpy()
      curves[f"{condition}:{begin}:rot"] = rot_curve.numpy()
      curves[f"{condition}:{begin}:count"] = np.array([row["samples"] for row in table])
    print(f"Evaluated {condition} with {len(batch)} trials", flush=True)
  summary = summarize(rows, [clip["name"] for clip in source["clips"]])
  confusion = torch.zeros(9, 9, dtype=torch.long)
  for item in attribution:
    confusion[item["clip"], item["predicted"]] += 1
  comparative = []
  draw_digest = hashlib.sha256(draws_path.read_bytes()).hexdigest()
  if args.compare_run:
    other = json.loads((args.compare_run / "summary.json").read_text())
    if other["draw_sha256"] != draw_digest:
      raise ValueError("Common-prefix comparison needs identical frozen draws")
    with np.load(args.compare_run / "curves.npz") as comparison:
      for key, curve in curves.items():
        if key.endswith(":pos"):
          count = key.removesuffix(":pos") + ":count"
          first, second, n = common_prefix(
            *map(
              torch.from_numpy,
              (curve, comparison[key], curves[count], comparison[count]),
            )
          )
          comparative.append(
            {
              "batch": key,
              "current_m": first.tolist(),
              "comparison_m": second.tolist(),
              "common_steps": n.tolist(),
            }
          )
  write_csv(out / "trials.csv", rows)
  write_csv(out / "clips.csv", summary)
  if attribution:
    write_csv(out / "localization.csv", attribution)
    write_csv(out / "timing.csv", timing_summary(attribution))
  if heatmap.any():
    np.save(out / "slot_age_heatmap.npy", heatmap.numpy())
  np.savez_compressed(out / "curves.npz", **curves)
  report = {
    "task": args.task,
    "arm": core.arm,
    "training_seed": run["seed"],
    "checkpoint": args.checkpoint,
    "t0_preview": core.t0_preview,
    "suite": args.suite,
    "intervention": args.intervention,
    "quick": args.quick,
    "draw_sha256": draw_digest,
    "isolated_export_passed": core.arm not in ORACLES,
    "clips": summary,
    "macro": macro_summary(summary),
    "clip_confusion": confusion.tolist(),
    "odometry_relative_errors": rpe,
    "slot_age_counts": heatmap.sum(dim=1).tolist(),
    "common_prefix": comparative,
  }
  (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
  print(out, flush=True)


if __name__ == "__main__":
  main()
