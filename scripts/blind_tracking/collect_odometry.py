"""Collect time-major training traces for fit_odometer.py on all nine clips."""

import argparse
from pathlib import Path
from typing import cast

import torch
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import EventTermCfg
from mjlab.tasks.blind_tracking import mdp
from mjlab.tasks.blind_tracking.env_cfg import (
  FULL_TASK,
  make_env_cfg,
  resolve_motion_file,
)
from mjlab.tasks.blind_tracking.evaluation import (
  apply_noise,
  counter_uniform,
  draw_key,
  keyed_startup_dr,
)
from mjlab.tasks.blind_tracking.motion import DEFAULT_MOTION_FILE, motion_digests
from mjlab.tasks.blind_tracking.odometry import planar_target
from mjlab.tasks.blind_tracking.sources import load_source
from mjlab.utils.torch import configure_torch_backends


@torch.inference_mode()
def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("output", type=Path)
  parser.add_argument("--teacher", required=True, help="Full T0 run")
  parser.add_argument("--student", required=True, help="Full reset-moe run")
  parser.add_argument("--motion-file", default=DEFAULT_MOTION_FILE)
  parser.add_argument("--seed", type=int, default=91337)
  parser.add_argument("--key-seed", type=int, default=803832)
  parser.add_argument("--repeats", type=int, default=20, help="Per controller and clip")
  args = parser.parse_args()
  device = "cuda:0"
  configure_torch_backends(allow_tf32=False)
  torch.manual_seed(args.seed)
  path = resolve_motion_file(args.motion_file)
  fingerprints = motion_digests(path)
  teacher, source = load_source(args.teacher, "t0", FULL_TASK, device, fingerprints)
  student, _ = load_source(args.student, "reset-moe", FULL_TASK, device, fingerprints)
  cfg = make_env_cfg(
    FULL_TASK,
    "t0",
    play=True,
    noise=False,
    dr=False,
    jitter=True,
    motion_file=path,
    t0_preview=source["t0_preview"],
  )
  batch = 18 * args.repeats
  cfg.scene.num_envs = batch
  # Include training contact sensors in the keyed evaluation environment.
  cfg.scene.sensors = make_env_cfg(FULL_TASK, "t0", motion_file=path).scene.sensors
  cfg.observations.pop("critic")
  keys = tuple(
    draw_key(args.key_seed, i % 9, "frame-zero-noisy", i // 9) for i in range(batch)
  )
  cfg.events["keyed_dr"] = EventTermCfg(
    func=keyed_startup_dr, mode="startup", params={"keys": keys}
  )
  env = ManagerBasedRlEnv(cfg, device=device)
  cmd = mdp.motion(env)
  rows = torch.arange(batch, device=device)
  use_student = (rows // 9 % 2).bool()
  cmd.forced_clips[:] = rows % 9
  # Three noisy frame-zero repeats per controller, then moving RSI starts
  # with room for a complete 60 second window and an approach.
  legal = cmd.slice_lengths[rows % 9] - 3200
  cmd.forced_frames[:] = (torch.rand(batch, device=device) * legal).long()
  cmd.forced_frames[:54] = 0
  key = torch.tensor(keys, device=device)
  cmd.reset_jitter = 2 * counter_uniform(key, 0, 600, 41) - 1
  obs, _ = env.reset()
  steps = 6101
  x = torch.empty(steps, batch, 93, device=device)
  pose = torch.empty(steps, batch, 3, device=device)
  contacts = torch.empty(steps, batch, 2, device=device)
  done = torch.empty(steps, batch, device=device, dtype=torch.bool)
  for step in range(steps):
    x[step] = apply_noise(cast(torch.Tensor, obs["actor"]), key, step)
    labels = mdp.physical_targets(env)
    pose[step] = planar_target(labels)
    contacts[step] = labels[:, 43:45]
    sensors = TensorDict({"actor": x[step]}, batch_size=[batch])
    base = student(sensors)
    target = teacher(sensors.set("geometry", obs["geometry"]))
    obs, _, term, timeout, _ = env.step(torch.where(use_student[:, None], base, target))
    done[step] = term | timeout
    student.reset(done[step])
    teacher.reset(done[step])
  env.close()
  torch.save(
    {
      "x": x.cpu(),
      "pose": pose.cpu(),
      "contacts": contacts.cpu(),
      "done": done.cpu(),
      "student": use_student.cpu(),
      "clip": (rows % 9).cpu(),
    },
    args.output,
  )


if __name__ == "__main__":
  main()
