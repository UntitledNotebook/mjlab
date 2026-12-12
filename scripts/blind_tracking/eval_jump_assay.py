"""Evaluate a full T0 checkpoint on paired approach-to-recovery jump windows."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from eval import make_eval_env, write_csv
from tensordict import TensorDict

from mjlab.tasks.blind_tracking.env_cfg import FULL_TASK, resolve_motion_file
from mjlab.tasks.blind_tracking.evaluation import SUITE_SEEDS, Trial, apply_noise
from mjlab.tasks.blind_tracking.events import Jump, find_jumps
from mjlab.tasks.blind_tracking.motion import DEFAULT_MOTION_FILE, motion_digests
from mjlab.tasks.blind_tracking.rl import BlindActor
from mjlab.tasks.blind_tracking.sources import load_source
from mjlab.tasks.scaletrack.motion import MotionLibrary
from mjlab.utils.torch import configure_torch_backends

LEADS = (50, 35, 75, 150)
CAUSES = ("survived", "height", "body", "tilt", "nonfinite", "end")


@torch.no_grad()
def simulate_windows(
  args: argparse.Namespace,
  model: BlindActor,
  events: list[Jump],
  lead: int,
  noisy: bool,
) -> list[dict]:
  repeats = 16 if noisy else 1
  condition = "RSI Noisy+DR+Jitter" if noisy else "RSI Clean"
  trials = [
    Trial(event.clip, condition, 10000 + 16 * i + r, event.peak - lead)
    for i, event in enumerate(events)
    for r in range(repeats)
  ]
  env, cmd, keys, _ = make_eval_env(
    args, "t0", args.motion_file, trials, args.seed, model.core.t0_preview
  )
  obs, _ = env.reset()
  model.reset()
  cause = torch.zeros_like(keys)
  maximum = torch.zeros_like(keys, dtype=torch.float)
  signed = torch.zeros_like(maximum)
  peak_step = torch.zeros_like(keys)
  last = torch.zeros_like(keys)
  # Step zero checks the start frame. The last check is at peak + 30.
  for step in range(lead + 31):
    inputs = TensorDict(obs, batch_size=[env.num_envs])
    if noisy:
      inputs["actor"] = apply_noise(inputs["actor"], keys, step)
    action = model(inputs)
    obs, _, terminated, truncated, _ = env.step(action)
    # Command advancement precedes returned observations. Read the very same
    # cached errors that triggered termination on the pre-advance frame.
    err = cmd.get_step_errors()
    alive = cause == 0
    dz = err["root_height"]
    larger = alive & (dz > maximum)
    signed = torch.where(larger, err["signed_height"], signed)
    maximum = torch.where(larger, dz, maximum)
    peak_step = torch.where(larger, step - lead, peak_step)
    last += alive.long()
    stopped = terminated | truncated
    reason = torch.where(err["root_tilt"] > 1, 3, 5)
    reason = torch.where(err["body_pos"].amax(-1) > 0.5, 2, reason)
    reason = torch.where(dz > 0.30, 1, reason)
    reason = torch.where(env.termination_manager.get_term("nonfinite"), 4, reason)
    cause = torch.where(alive & stopped, reason, cause)
    done = stopped.nonzero().flatten()
    if done.numel():
      obs, _ = env.reset(env_ids=done)
  env.close()
  rows = []
  scores = torch.stack((cause, maximum, signed, peak_step, last), dim=1).tolist()
  for i, (trial, score) in enumerate(zip(trials, scores, strict=True)):
    event = events[i // repeats]
    outcome, max_height, signed_height, relative_step, steps = score
    rows.append(
      {
        "clip": event.clip,
        "peak": event.peak,
        "high": event.high,
        "chain_start": event.chain_start,
        "lead": lead,
        "condition": condition,
        "repeat": trial.repeat,
        "start": trial.start,
        "steps": int(steps),
        "cause": CAUSES[int(outcome)],
        "last_relative_frame": int(steps) - 1 - lead,
        "signed_height_m": signed_height,
        "max_dz_m": max_height,
        "max_dz_relative_frame": int(relative_step),
        "margin_m": 0.30 - max_height,
        "safe": outcome == 0 and max_height <= 0.28,
      }
    )
  return rows


def summarize(rows: list[dict]) -> dict:
  causes = Counter(row["cause"] for row in rows)
  return {
    "n": len(rows),
    **{name: causes[name] for name in CAUSES},
    "safe": sum(row["safe"] for row in rows),
    "median_margin_mm": float(np.median([row["margin_m"] for row in rows])) * 1000,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--motion-file", default=DEFAULT_MOTION_FILE)
  parser.add_argument("--seed", type=int, default=837461)
  args = parser.parse_args()
  if args.seed in SUITE_SEEDS.values():
    parser.error("Use a held-out key seed disjoint from dev and fresh")
  args.task = FULL_TASK
  args.motion_file = resolve_motion_file(args.motion_file)
  configure_torch_backends(allow_tf32=False)
  model, source = load_source(
    args.checkpoint, "t0", FULL_TASK, "cuda:0", motion_digests(args.motion_file)
  )
  events = find_jumps(MotionLibrary(args.motion_file, "cpu"))
  if (len(events), sum(e.high for e in events)) != (94, 33):
    raise ValueError("Expected 33 high and 61 lower jumps in the nine full takes")
  args.output.mkdir(exist_ok=True, parents=True)
  rows = []
  summary = {}
  for lead in LEADS:
    for noisy in (False, True):
      windows = simulate_windows(args, model, events, lead, noisy)
      rows.extend(windows)
      for high in (True, False):
        key = f"{lead}-{'noisy' if noisy else 'clean'}-{'high' if high else 'lower'}"
        summary[key] = summarize([w for w in windows if w["high"] == high])
        print(key, summary[key], flush=True)
  write_csv(args.output / "jumps.csv", rows)
  report = {"source": source, "seed": args.seed, "summary": summary}
  (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
  main()
