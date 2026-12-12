"""Decision-time targets, reference statistics and masked auxiliary losses."""

import math

import torch
from torch import nn
from torch.distributed import distributed_c10d as dist
from torch.nn import functional as F

from mjlab.utils.lab_api.math import quat_apply_inverse

from .motion import BlindTrackingMotion, heading_quat
from .policy import DETACHED, FrozenRolloutNormalizer, HierarchicalHead

FUTURE_ARMS = ("future", "phys-future", "detached")
PHYSICAL_ARMS = ("physical", "phys-future")


def masked_mean(value: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
  """Every rank participates, including ranks with zero valid labels."""
  count = valid.sum().to(value.dtype)
  if dist.is_initialized():
    dist.all_reduce(count)
    count = count.clamp_min(1) / dist.get_world_size()
  else:
    count = count.clamp_min(1)
  return torch.where(valid, value, 0.0).sum() / count


def regression(
  pred: torch.Tensor,
  standardized: torch.Tensor,
  valid: torch.Tensor,
) -> torch.Tensor:
  target = torch.where(valid[..., None], standardized, 0.0)
  error = F.smooth_l1_loss(pred, target, reduction="none").mean(-1)
  return masked_mean(error, valid)


def phase_loss(prediction: torch.Tensor, indices: torch.Tensor):
  _, local, length, _ = indices.unbind(-1)
  logits, offsets = prediction.chunk(2, dim=-1)
  p = 256 * local / (length - 1)
  bins = p.long().clamp_max(255)
  sub = offsets.gather(-1, bins.unsqueeze(-1)).squeeze(-1).sigmoid()
  return F.cross_entropy(logits.flatten(0, -2), bins.flatten()) / math.log(
    256
  ) + F.smooth_l1_loss(sub, p - bins)


def clip_loss(logits: torch.Tensor, clips: torch.Tensor, reduction: str = "mean"):
  return F.cross_entropy(
    logits.flatten(0, -2), clips.flatten(), reduction=reduction
  ) / math.log(9)


def hierarchical_loss(
  head: HierarchicalHead,
  h: torch.Tensor,
  indices: torch.Tensor,
  staged: bool = False,
) -> torch.Tensor:
  clip, frame, length, age = indices.unbind(-1)
  seconds = (length + 49) // 50
  seconds_logits = head.second_logits(h, clip)
  sec_classes = torch.arange(seconds_logits.shape[-1], device=h.device)
  log_second = seconds_logits.masked_fill(
    sec_classes >= seconds[..., None], float("-inf")
  ).log_softmax(-1)
  neighbors = frame[..., None] + torch.arange(-1, 2, device=h.device)
  valid = (neighbors >= 0) & (neighbors < length[..., None])
  mass = h.new_tensor((1, 2, 1)) * valid
  mass = mass / mass.sum(-1, keepdim=True)
  neighbors = neighbors.clamp_min(0).minimum(length[..., None] - 1)
  sec, frac = neighbors // 50, neighbors % 50
  sec_loss = -(log_second.gather(-1, sec) * mass).sum(-1) / seconds.clamp_min(2).log()

  within_logits = head.frame_logits(
    h.unsqueeze(-2),
    clip.unsqueeze(-1),
    sec,
  )
  within_count = (length[..., None] - sec * 50).clamp(max=50)
  frames = torch.arange(50, device=h.device)
  log_within = within_logits.masked_fill(
    frames >= within_count[..., None], float("-inf")
  ).log_softmax(-1)
  frame_scale = math.log(50) if staged else within_count.clamp_min(2).log()
  frame_loss = -(
    mass * log_within.gather(-1, frac[..., None]).squeeze(-1) / frame_scale
  ).sum(-1)
  id_loss = clip_loss(head.clip(h), clip, reduction="none").view_as(frame)
  loss = id_loss + sec_loss + frame_loss
  if staged:
    weight = torch.where(age < 15, 3.0, 1.0)
    return (loss * weight).sum() / weight.sum()
  return loss.mean() / 3


class ReferenceTargets:
  """Compute targets only for the replay block and fit equal-clip moments once."""

  def __init__(self, motion: BlindTrackingMotion, width: int, offsets: tuple[int, ...]):
    self.motion = motion
    self.width = width
    self.offsets = torch.tensor(offsets, device=motion.device)
    moments = []
    for clip, length in enumerate(motion.slice_lengths.tolist()):
      frames = torch.arange(length, device=motion.device)
      ids = torch.full_like(frames, clip)
      data, valid = self._raw(ids, frames, motion.slice_lengths[ids])
      values = data[valid].double()
      moments.append(torch.stack((values.mean(0), values.square().mean(0))))
    mean, squares = torch.stack(moments).mean(0)
    self.mean = mean.float()
    self.std = (squares - mean.square()).clamp_min(1e-8).sqrt().float()

  def _raw(self, clips: torch.Tensor, frames: torch.Tensor, lengths: torch.Tensor):
    cmd = self.motion
    future = frames[:, None] + self.offsets
    valid = future < lengths[:, None]
    pos, quat, lin, _ = cmd.sample_bodies(future, clips)
    heading = heading_quat(quat[:, :, 0])
    if self.width == 12:
      chosen = [10, 13, 3, 6]
      target = quat_apply_inverse(
        heading[:, :, None].expand(-1, -1, 4, -1), pos[:, :, chosen] - pos[:, :, :1]
      ).flatten(-2)
    else:
      nav = None
      if self.width in (5, 40):
        current_pos, current_quat, _, _ = cmd.sample_bodies(frames, clips)
        current = heading_quat(current_quat[:, 0])
        delta_pos = quat_apply_inverse(
          current[:, None].expand_as(heading), pos[:, :, 0] - current_pos[:, None, 0]
        )[..., :2]
        yaw = 2 * (
          torch.atan2(heading[..., 3], heading[..., 0])
          - torch.atan2(current[..., 3], current[..., 0])[:, None]
        )
        nav = torch.cat((delta_pos, yaw.sin()[..., None], yaw.cos()[..., None]), -1)
        if self.width == 5:
          return torch.cat((nav, pos[:, :, 0, 2:3]), -1), valid
      q, _ = cmd.sample_joints(future, clips)
      gravity = q.new_tensor((0, 0, -1)).expand_as(pos[:, :, 0])
      target = torch.cat(
        (
          q,
          pos[:, :, 0, 2:3],
          quat_apply_inverse(quat[:, :, 0], gravity),
          quat_apply_inverse(heading, lin[:, :, 0]),
        ),
        -1,
      )
      if nav is not None:
        target = torch.cat((target, nav), -1)
    return target, valid

  @torch.no_grad()
  def batch(self, indices: torch.Tensor):
    flat = indices.flatten(0, -2)
    raw, valid = self._raw(flat[:, 0], flat[:, 1], flat[:, 2])
    shape = (*indices.shape[:-1], self.offsets.numel())
    return ((raw - self.mean) / self.std).reshape(*shape, self.width), valid.reshape(
      shape
    )


class SlowTargets:
  def __init__(self, motion: BlindTrackingMotion, width: int):
    self.kinematics = ReferenceTargets(motion, width, (1, 4, 8, 16))
    self.navigation = ReferenceTargets(motion, 5, (50, 100))


def second_loss(logits: torch.Tensor, frame: torch.Tensor, length: torch.Tensor):
  """Interpolate adjacent second labels, assigning all tail mass to the last."""
  second = frame // 50
  following = (second + 1).minimum((length - 1) // 50)
  logs = logits.log_softmax(-1)
  pair = logs.gather(-1, torch.stack((second, following), -1))
  return -torch.lerp(pair[..., 0], pair[..., 1], (frame % 50) / 50) / math.log(
    logits.shape[-1]
  )


class AuxiliaryHeads(nn.Module):
  def __init__(
    self,
    arm: str,
    seconds: int,
    width: int,
    memory: bool,
    *,
    hierarchy_nonlinear: bool = True,
    blind_aux: bool = False,
  ):
    super().__init__()
    if blind_aux:
      arm = "phys-future"
    self.arm = arm
    self.memory = memory
    if arm in ("clip-head", "clip-phase"):
      self.clip = nn.Linear(512, 9)
    if arm in ("phase-head", "clip-phase"):
      self.phase = nn.Linear(512, 512)
    if arm == "future-pose":
      self.future_pose = nn.Linear(512, 24)
    if arm in PHYSICAL_ARMS or arm == "staged":
      self.physical = nn.Linear(512, 45)
    if arm in ("future", "phys-future"):
      self.future = nn.Linear(512, 5 * width)
    if arm == "hier-time":
      self.hierarchy = HierarchicalHead(seconds, nonlinear=hierarchy_nonlinear)
    if arm == "dynamics":
      self.dynamics = nn.Linear(512 + 29, 64)
      self.dynamics_stats = FrozenRolloutNormalizer(64, epsilon=1e-4)
    if memory:
      self.slow = nn.Linear(128, 4 * width + 5)
      self.macro = nn.Linear(128, 9 + seconds + 10)
    self.physical_stats = FrozenRolloutNormalizer(43, epsilon=1e-4)

  def physical_loss(
    self,
    pred: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
  ) -> torch.Tensor:
    normalized = self._physical_reference(target)
    reg = [
      F.smooth_l1_loss(
        pred[..., start:end], normalized[..., start:end], reduction="none"
      ).mean(-1)
      for start, end in ((0, 3), (3, 4), (4, 43))
    ]
    reg.append(
      F.binary_cross_entropy_with_logits(
        pred[..., 43:], target[..., 43:45], reduction="none"
      ).mean(-1)
    )
    loss = torch.stack(reg).mean(0)
    return loss.mean() if weight is None else (loss * weight).sum() / weight.sum()

  def _physical_reference(self, physical: torch.Tensor) -> torch.Tensor:
    return (physical[..., :43] - self.physical_stats.mean) / (
      self.physical_stats.std.clamp_min(1e-4)
    )

  def memory_loss(self, slow_m, physical, indices, targets: SlowTargets):
    ticks = indices[..., 3] % 5 == 0
    sample = indices[ticks]
    clip, frame, length, _ = sample.unbind(-1)
    physical = physical[ticks]
    prediction = self.slow(slow_m[ticks])
    macro = self.macro(slow_m[ticks])
    target, mask = targets.kinematics.batch(sample)
    nav, nav_mask = targets.navigation.batch(sample)
    vel = F.smooth_l1_loss(
      prediction[..., :3], self._physical_reference(physical)[..., :3], reduction="none"
    ).mean(-1)
    contact = F.binary_cross_entropy_with_logits(
      prediction[..., 3:5], physical[..., 43:45], reduction="none"
    ).mean(-1)
    kinematics = regression(prediction[..., 5:].reshape_as(target), target, mask)
    identity = clip_loss(macro[:, :9], clip, reduction="none")
    timing = second_loss(macro[:, 9:-10], frame, length)
    navigation = regression(macro[:, -10:].reshape_as(nav), nav, nav_mask)
    per_tick = (vel + contact) / 2 + identity + timing
    return (
      masked_mean(per_tick, torch.ones_like(clip, dtype=torch.bool))
      + kinematics
      + navigation
    ) / 5

  def core_loss(
    self,
    core,
    h,
    indices,
    physical,
    target,
    mask,
    action,
    next_obs,
    valid,
    latent,
  ):
    arm = self.arm
    if arm == "staged":
      weight = torch.where(indices[..., 3] < 15, 3.0, 1.0)
      return hierarchical_loss(core.hierarchy, h, indices, staged=True) + (
        0.25 * self.physical_loss(self.physical(h), physical, weight)
      )
    losses = []
    if arm in ("clip-head", "clip-phase"):
      losses.append(clip_loss(self.clip(h), indices[..., 0]))
    if arm in ("phase-head", "clip-phase"):
      losses.append(phase_loss(self.phase(h), indices))
    if arm in ("explicit", "hybrid"):
      losses.extend(
        (
          clip_loss(core.coordinates.clip(h), indices[..., 0]),
          phase_loss(core.coordinates.phase(h), indices),
        )
      )
    if arm == "future-pose":
      losses.append(regression(self.future_pose(h).reshape_as(target), target, mask))
    if arm in PHYSICAL_ARMS:
      losses.append(self.physical_loss(self.physical(h), physical))
    if arm in ("future", "phys-future"):
      losses.append(regression(self.future(h).reshape_as(target), target, mask))
    if arm == "hier-time":
      losses.append(hierarchical_loss(self.hierarchy, h, indices))
    if arm == "dynamics":
      pred = self.dynamics(torch.cat((h, action), -1))
      losses.append(regression(pred, self.dynamics_stats(next_obs), valid))
    if arm in DETACHED:
      pred, future = core.estimator_outputs(h)
      losses.append(self.physical_loss(pred, physical))
      if arm == "t0-latent":
        losses.append((1 - F.cosine_similarity(future, latent, dim=-1)).mean())
      else:
        losses.append(regression(future.reshape_as(target), target, mask))
    return torch.stack(losses).mean() if losses else h.sum() * 0.0
