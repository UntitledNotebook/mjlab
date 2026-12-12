"""Fit a frozen memory odometer on moving teacher and student traces.

The input torch file contains time-major x (raw 93D), pose (world x, y, yaw),
contacts (two labels) and done (boolean, true after the action on that row).
All labels are from the simulated robot at decision time, before stepping.
"""

import argparse
from pathlib import Path

import torch

from mjlab.tasks.blind_tracking.odometry import Odometer, odometry_loss
from mjlab.utils.torch import configure_torch_backends


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("traces", type=Path)
  parser.add_argument("output", type=Path)
  parser.add_argument("--init", type=Path, help="Optional mem-odom checkpoint")
  parser.add_argument("--steps", type=int, default=150)
  parser.add_argument("--batch-size", type=int, default=32)
  parser.add_argument("--seed", type=int, default=677)
  parser.add_argument("--lr", type=float, default=1e-3)
  parser.add_argument("--device", default="cuda:0")
  args = parser.parse_args()
  configure_torch_backends(allow_tf32=False)
  torch.manual_seed(args.seed)
  device = args.device
  model = Odometer().to(device)
  if args.init:
    actor = torch.load(args.init, weights_only=True, map_location="cpu")[
      "actor_state_dict"
    ]
    prefix = "core.memory.odometer."
    model.load_state_dict(
      {k.removeprefix(prefix): v for k, v in actor.items() if k.startswith(prefix)}
    )
  data = torch.load(args.traces, weights_only=True, map_location="cpu")
  x, pose, contacts, done = (
    data[key].to(device) for key in ("x", "pose", "contacts", "done")
  )
  if x.shape[0] < 3001:
    raise ValueError("60 s training requires at least 3,001 contiguous observations")
  optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
  schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, args.steps, eta_min=args.lr * 0.05
  )
  for step in range(1, args.steps + 1):
    rows = torch.randint(x.shape[1], (args.batch_size,), device=device)
    start = torch.randint(x.shape[0] - 3000, (args.batch_size,), device=device)
    times = start + torch.arange(3001, device=device)[:, None]
    raw = x[times, rows]
    resets = done[times[:-1], rows]
    predicted, logits = model.training_sequence(raw, model.initial(raw[0]), resets)
    loss = odometry_loss(
      predicted, pose[times, rows], logits, contacts[times, rows], resets
    )
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    schedule.step()
    if step == 1 or step % 10 == 0 or step == args.steps:
      print(f"step {step} loss {float(loss.detach()):.5f}", flush=True)
      torch.save(model.state_dict(), args.output)


if __name__ == "__main__":
  main()
