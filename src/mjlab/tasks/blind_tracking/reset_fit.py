"""Offline supervision from training motions only, independent of simulator draws."""

import time

import torch

from mjlab.tasks.scaletrack.g1 import JOINT_NAMES, robot_cfg
from mjlab.tasks.scaletrack.motion import MotionLibrary

from .motion import motion_slices
from .policy import ResetEstimator

BATCH_SIZE = 2048


def joint_defaults(device: torch.device) -> tuple[torch.Tensor, ...]:
  """Read G1 defaults and soft position limits in the sensor's joint order."""
  cfg = robot_cfg()
  model = cfg.build().compile()
  ids = [model.joint(name).id for name in JOINT_NAMES]
  q = model.key("init_state").qpos[model.jnt_qposadr[ids]]
  default = torch.as_tensor(q, device=device, dtype=torch.float32)
  limits = torch.as_tensor(model.jnt_range[ids], device=device, dtype=torch.float32)
  lo, hi = limits.unbind(1)
  assert cfg.articulation is not None
  center = (lo + hi) / 2
  radius = (hi - lo) * 0.5 * cfg.articulation.soft_joint_pos_limit_factor
  return default, center - radius, center + radius


def fit_reset_estimator(
  estimator: ResetEstimator, motion_file: str, full: bool
) -> dict:
  device = estimator.mean.device
  library = MotionLibrary(motion_file, str(device))
  offsets, lengths = motion_slices(library, full)
  if lengths.max() > estimator.scope_frames:
    raise ValueError("A training clip exceeds the controller's frame range")
  starts = lengths.cumsum(0) - lengths
  rows = torch.arange(int(lengths.sum()), device=device)
  rows += (offsets - starts).repeat_interleave(lengths)
  q = library.data["joint_pos"][rows]
  v = library.data["joint_vel"][rows]
  default, lo, hi = joint_defaults(device)
  clean = torch.cat((q - default, 0.2 * v), 1)
  estimator.mean.copy_(clean.mean(0))
  estimator.scale.copy_(clean.std(0).clamp_min(0.1))

  def sample() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    clip = torch.randint(9, (BATCH_SIZE,), device=device)
    frame = (torch.rand(BATCH_SIZE, device=device) * (lengths[clip] - 50)).long()
    frame[: BATCH_SIZE // 20] = 0
    row = starts[clip] + frame
    noise = torch.rand(BATCH_SIZE, 4, 29, device=device) * 2 - 1
    angle = (q[row] + 0.1 * noise[:, 0]).clamp(lo, hi)
    pos = angle + 0.01 * (noise[:, 1] + noise[:, 2]) - default
    vel = 0.2 * (v[row] + 0.5 * noise[:, 3])
    return torch.cat((pos, vel), 1), clip, frame

  steps = 4800 if full else 600
  estimator.requires_grad_(True)
  optimizer = torch.optim.AdamW(estimator.parameters(), lr=0.002, fused=True)
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=steps, eta_min=0.0002
  )
  torch.cuda.synchronize(device)
  start = time.perf_counter()
  for _ in range(steps):
    features, clip, frame = sample()
    normalized = (features - estimator.mean) / estimator.scale
    with torch.autocast("cuda", dtype=torch.bfloat16):
      logits = estimator.net(normalized)
    index = clip * estimator.bins + frame // estimator.spacing
    fraction = (frame % estimator.spacing) / estimator.spacing
    logp = logits.float().log_softmax(1)
    pair = logp.gather(1, torch.stack((index, index + 1), 1))
    loss = -((1 - fraction) * pair[:, 0] + fraction * pair[:, 1]).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    scheduler.step()
  torch.cuda.synchronize(device)
  elapsed = time.perf_counter() - start
  estimator.requires_grad_(False)

  # Score an independent synthetic batch through the deployment decoder.
  features, clip, frame = sample()
  raw = features.new_zeros((BATCH_SIZE, 93))
  raw[:, 6:35] = features[:, :29]
  raw[:, 35:64] = features[:, 29:] / 4
  predicted, estimate = estimator.decode(raw)
  correct = predicted == clip
  error = (estimate - frame).abs()
  return {
    "clip_lengths": lengths.tolist(),
    "fit_steps": steps,
    "batch_size": BATCH_SIZE,
    "synthetic_reset_examples": steps * BATCH_SIZE,
    "fit_wall_s": elapsed,
    "synthetic_validation": {
      "examples": BATCH_SIZE,
      "correct_clip": int(correct.sum()),
      "exact": int((correct & (error == 0)).sum()),
      "within_five": int((correct & (error <= 5)).sum()),
    },
  }
