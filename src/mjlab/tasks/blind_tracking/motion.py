"""Multi-clip rigid reference clock, resets and local tracking errors."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch

from mjlab.managers import CommandTerm
from mjlab.tasks.scaletrack.g1 import JOINT_NAMES, TRACKED_BODIES
from mjlab.tasks.scaletrack.motion import MotionLibrary, _motion_entries
from mjlab.tasks.tracking.mdp.commands import FileMotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import VELOCITY_RANGE
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  normalize,
  quat_apply,
  quat_apply_inverse,
  quat_error_magnitude,
  quat_from_euler_xyz,
  quat_inv,
  quat_mul,
)

from .events import EventSampler

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


def heading_quat(quat: torch.Tensor) -> torch.Tensor:
  """Extract yaw-only heading quaternion, well-conditioned even near +-90 deg pitch.

  Selects the horizontal projection of whichever body X or Y axis has larger
  planar norm. Because an SE(2) yaw rotation rotates both axes identically in XY,
  the selected axis and shift behave equivariantly under arbitrary world yaw.
  """
  rot = matrix_from_quat(quat)
  x_xy = rot[..., :2, 0]
  y_xy = rot[..., :2, 1]
  use_x = x_xy.square().sum(dim=-1) >= y_xy.square().sum(dim=-1)
  yaw_x = torch.atan2(x_xy[..., 1], x_xy[..., 0])
  yaw_y = torch.atan2(-y_xy[..., 0], y_xy[..., 1])
  yaw = torch.where(use_x, yaw_x, yaw_y)
  half = 0.5 * yaw
  out = torch.zeros_like(quat)
  out[..., 0] = torch.cos(half)
  out[..., 3] = torch.sin(half)
  return out


DEFAULT_MOTION_FILE = "motions/scaletrack/mixed_teacher_v5.yaml"


def file_sha256(filename: Path) -> str:
  checksum = sha256()
  with filename.open("rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
      checksum.update(block)
  return checksum.hexdigest()


def motion_digests(path: str) -> dict:
  manifest = Path(path).resolve()
  return {
    "path": str(manifest),
    "sha256": file_sha256(manifest),
    "clips": [
      {"name": name, "path": str(clip.resolve()), "sha256": file_sha256(clip)}
      for name, (clip, _) in _motion_entries(manifest).items()
    ],
  }


def validate_motions(source: dict, expected: dict) -> None:
  """Check both the manifest and the nine ordered clip contents across mounts."""
  clips = [clip["sha256"] for clip in source["clips"]]
  if (
    source["sha256"] != expected["sha256"]
    or len(clips) != 9
    or clips != [clip["sha256"] for clip in expected["clips"]]
  ):
    raise ValueError("The motion data differ from the training manifest")


def motion_slices(
  library: MotionLibrary, full: bool
) -> tuple[torch.Tensor, torch.Tensor]:
  if len(library.names) != 9:
    raise ValueError("Expected nine clips")
  if not full and (library.lengths < 2250).any():
    raise ValueError("Each excerpt source must contain at least 2250 frames")
  starts = library.starts + (0 if full else 750)
  lengths = library.lengths if full else torch.full_like(library.lengths, 1500)
  if (lengths <= 50).any():
    raise ValueError("Each clip must contain at least 51 frames for legal RSI")
  return starts, lengths


def interpolate(
  data: torch.Tensor,
  frames: torch.Tensor,
  starts: torch.Tensor,
  ends: torch.Tensor,
  quaternion: bool = False,
) -> torch.Tensor:
  """Address only within the explicitly selected clip, including fractional frames."""
  shape = (-1,) + (1,) * (frames.ndim - 1)
  ends = ends.reshape(shape)
  starts = starts.reshape(shape)
  local = frames.clamp(min=0).minimum(ends)
  first = local.long()
  left = data[starts + first]
  if not frames.is_floating_point():
    return left
  right = data[starts + (first + 1).minimum(ends)]
  alpha = (local - first).reshape(local.shape + (1,) * (left.ndim - local.ndim))
  if quaternion:
    right = torch.where((left * right).sum(dim=-1, keepdim=True) < 0, -right, right)
    return normalize(torch.lerp(left, right, alpha))
  return torch.lerp(left, right, alpha)


def local_errors(
  ref: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
  robot: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> dict[str, torch.Tensor]:
  ref_pos, ref_quat, ref_lin, ref_ang = ref
  pos, quat, lin, ang = robot
  ref_heading = heading_quat(ref_quat[:, 0])[:, None].expand_as(ref_quat)
  heading = heading_quat(quat[:, 0])[:, None].expand_as(quat)
  gravity = pos.new_tensor((0, 0, -1)).expand_as(pos[:, 0])
  return {
    "root_height": (ref_pos[:, 0, 2] - pos[:, 0, 2]).abs(),
    "signed_height": ref_pos[:, 0, 2] - pos[:, 0, 2],
    "root_tilt": (
      quat_apply_inverse(ref_quat[:, 0], gravity)
      - quat_apply_inverse(quat[:, 0], gravity)
    ).norm(dim=-1),
    "body_pos": (
      quat_apply_inverse(ref_heading[:, 1:], ref_pos[:, 1:] - ref_pos[:, :1])
      - quat_apply_inverse(heading[:, 1:], pos[:, 1:] - pos[:, :1])
    ).norm(dim=-1),
    "body_rot": quat_error_magnitude(
      quat_mul(quat_inv(ref_heading), ref_quat),
      quat_mul(quat_inv(heading), quat),
    ),
    "body_lin_vel": (
      quat_apply_inverse(ref_heading, ref_lin) - quat_apply_inverse(heading, lin)
    ).norm(dim=-1),
    "body_ang_vel": (
      quat_apply_inverse(ref_heading, ref_ang) - quat_apply_inverse(heading, ang)
    ).norm(dim=-1),
  }


@dataclass(kw_only=True)
class BlindTrackingMotionCfg(FileMotionCommandCfg):
  preview_offsets: tuple[int, ...] = ()
  full: bool = False
  play: bool = False
  rsi_jitter: bool = True
  sampler: Literal["uniform", "hard", "event-hard"] = "uniform"
  seed: int = 0

  def build(self, env: ManagerBasedRlEnv) -> BlindTrackingMotion:
    return BlindTrackingMotion(self, env)


class BlindTrackingMotion(CommandTerm):
  cfg: BlindTrackingMotionCfg

  def __init__(self, cfg: BlindTrackingMotionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene["robot"]
    self.library = MotionLibrary(cfg.motion_file, self.device, pool_size_mib=None)
    self.slice_starts, self.slice_lengths = motion_slices(self.library, cfg.full)
    self.rng = torch.Generator(device=self.device).manual_seed(cfg.seed)
    self.events = (
      EventSampler(self.library, cfg.seed + 2) if cfg.sampler == "event-hard" else None
    )
    self.jitter_rng = torch.Generator(device=self.device).manual_seed(cfg.seed + 1)
    self.env_ids = torch.arange(self.num_envs, device=self.device)
    self.clip_ids = self.env_ids % 9
    self.time_steps = torch.zeros_like(self.env_ids)
    self.start_frames = torch.zeros_like(self.env_ids)
    self.start_source = torch.zeros_like(self.env_ids)
    self.episode_uid = torch.zeros_like(self.env_ids)
    self.episode_age = torch.zeros_like(self.env_ids)
    self.just_reset = torch.zeros_like(self.env_ids, dtype=torch.bool)
    self.rsi_eligible = torch.zeros_like(self.just_reset)
    self.failure_ema = torch.full((9, 100), 0.5, device=self.device)
    self.forced_clips = torch.full_like(self.env_ids, -1)
    self.forced_frames = torch.zeros_like(self.env_ids)
    self.reset_jitter: torch.Tensor | None = None
    self.neutral_reset = False
    self.joint_ids = torch.tensor(
      self.robot.find_joints(JOINT_NAMES, preserve_order=True)[0], device=self.device
    )
    self.body_ids = torch.tensor(
      self.robot.find_bodies(TRACKED_BODIES, preserve_order=True)[0], device=self.device
    )
    self.num_bodies = len(TRACKED_BODIES)
    self.actor_offsets = torch.tensor(
      (0, 1, 2, 4, 8, *cfg.preview_offsets), device=self.device
    )
    self.critic_offsets = torch.tensor((0, 1, 2, 4, 8, 16, 32), device=self.device)
    self._cached_step = -1
    self._step_errors: dict[str, torch.Tensor] = {}
    self.metrics["clip_progress"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def start_offsets(self) -> torch.Tensor:
    return self.slice_starts[self.clip_ids]

  @property
  def clip_lengths(self) -> torch.Tensor:
    return self.slice_lengths[self.clip_ids]

  @property
  def last_frames(self) -> torch.Tensor:
    return self.clip_lengths - 1

  @property
  def next_frames(self) -> torch.Tensor:
    return (self.time_steps + 1).minimum(self.last_frames)

  @property
  def command(self) -> torch.Tensor:
    return self.sample_joints(self.time_steps, self.clip_ids)[0]

  @property
  def robot_body_pos_w(self) -> torch.Tensor:
    return self.robot.data.body_link_pos_w[:, self.body_ids]

  @property
  def robot_body_quat_w(self) -> torch.Tensor:
    return self.robot.data.body_link_quat_w[:, self.body_ids]

  @property
  def robot_body_lin_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_com_lin_vel_w[:, self.body_ids]

  @property
  def robot_body_ang_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_com_ang_vel_w[:, self.body_ids]

  def _sample(self, field: str, frames: torch.Tensor, clips: torch.Tensor):
    return interpolate(
      self.library.data[field],
      frames,
      self.slice_starts[clips],
      self.slice_lengths[clips] - 1,
      field == "body_quat_w",
    )

  def sample_joints(self, frames: torch.Tensor, clip_ids: torch.Tensor):
    return (
      self._sample("joint_pos", frames, clip_ids),
      self._sample("joint_vel", frames, clip_ids),
    )

  def sample_bodies(self, frames: torch.Tensor, clip_ids: torch.Tensor):
    return (
      self._sample("body_pos_w", frames, clip_ids),
      self._sample("body_quat_w", frames, clip_ids),
      self._sample("body_lin_vel_w", frames, clip_ids),
      self._sample("body_ang_vel_w", frames, clip_ids),
    )

  def future(self, env_ids: torch.Tensor, offsets: torch.Tensor):
    frames = self.time_steps[env_ids, None] + offsets
    return frames, frames <= self.last_frames[env_ids, None]

  def errors(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
    return local_errors(
      self.sample_bodies(frames, self.clip_ids),
      (
        self.robot_body_pos_w - self._env.scene.env_origins[:, None],
        self.robot_body_quat_w,
        self.robot_body_lin_vel_w,
        self.robot_body_ang_vel_w,
      ),
    )

  def get_step_errors(self) -> dict[str, torch.Tensor]:
    step = self._env.common_step_counter
    if self._cached_step != step:
      self._step_errors = self.errors(self.time_steps)
      self._cached_step = step
    return self._step_errors

  @property
  def last_step_body_pos_error(self) -> torch.Tensor:
    """Per-environment position error evaluated by rewards before auto-reset."""
    return self._step_errors["body_pos"].mean(-1)

  def _uniform(self, shape: tuple[int, ...], *, jitter: bool = False) -> torch.Tensor:
    return torch.rand(
      shape, device=self.device, generator=self.jitter_rng if jitter else self.rng
    )

  def _sample_starts(self, clips: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if self.events is not None:
      return self.events.sample_with_source(clips)
    count = clips.numel()
    legal = self.slice_lengths[clips] - 50
    zero = self._uniform((count,)) < (0.25 if self.cfg.full else 0.0)
    fraction = self._uniform((count,))
    if self.cfg.sampler == "hard":
      boundaries = torch.arange(101, device=self.device) * legal[:, None] // 100
      sizes = boundaries.diff(dim=-1)
      rates = (self.failure_ema[clips] + 0.02) * (sizes > 0)
      p = 0.5 * sizes / legal[:, None] + 0.5 * rates / rates.sum(-1, keepdim=True)
      bins = torch.multinomial(p, 1, generator=self.rng)
      first = boundaries.gather(1, bins).squeeze(1)
      starts = first + (fraction * sizes.gather(1, bins).squeeze(1)).long()
    else:
      starts = (fraction * legal).long()
    return torch.where(zero, 0, starts), (~zero).long()

  def observe_rsi(self, failed: torch.Tensor) -> None:
    """Update the five-second failure rates only once per eligible episode."""
    age = self.episode_age + 1
    observed = self.rsi_eligible & ((age == 250) | (failed & (age < 250)))
    legal = self.clip_lengths - 50
    bins = ((self.start_frames + 1) * 100 - 1) // legal
    index = (self.clip_ids * 100 + bins)[observed]
    counts = self.failure_ema.new_zeros(900).scatter_add_(
      0, index, torch.ones_like(index, dtype=self.failure_ema.dtype)
    )
    failures = torch.zeros_like(counts).scatter_add_(0, index, failed[observed].float())
    rate = ((failures + 0.5) / (counts + 1)).reshape_as(self.failure_ema)
    self.failure_ema.lerp_(rate, 0.1 * (counts.view_as(rate) > 0))
    self.rsi_eligible &= ~observed

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    count = env_ids.numel()
    forced = self.forced_clips[env_ids] >= 0
    if self.cfg.play:
      clips = env_ids % 9
      frames = torch.zeros_like(clips)
      source = torch.zeros_like(clips)
    else:
      clips = torch.randint(9, (count,), device=self.device, generator=self.rng)
      frames, source = self._sample_starts(clips)
    clips = torch.where(forced, self.forced_clips[env_ids], clips)
    frames = torch.where(forced, self.forced_frames[env_ids], frames)
    self.clip_ids[env_ids] = clips
    self.time_steps[env_ids] = frames
    self.start_frames[env_ids] = frames
    self.episode_uid[env_ids] += 1
    self.episode_age[env_ids] = 0
    self.start_source[env_ids] = source
    self.rsi_eligible[env_ids] = (source != 0) & ~forced
    self.just_reset[env_ids] = True
    self._cached_step = -1

    p, q, v, w = self.sample_bodies(frames, clips)
    origin = self._env.scene.env_origins[env_ids]
    pos = p[:, 0] + origin
    quat = q[:, 0]
    vel = torch.cat((v[:, 0], w[:, 0]), dim=-1)
    joints, joint_vel = self.sample_joints(frames, clips)
    if self.neutral_reset:
      root = self.robot.data.default_root_state[env_ids]
      pos, quat, vel = root[:, :3] + origin, root[:, 3:7], root[:, 7:]
      joints = self.robot.data.default_joint_pos[env_ids][:, self.joint_ids]
      joint_vel = torch.zeros_like(joints)
    if self.cfg.rsi_jitter:
      noise = (
        self._uniform((count, 41), jitter=True) * 2 - 1
        if self.reset_jitter is None
        else self.reset_jitter[env_ids]
      )
      pose = noise[:, :6] * pos.new_tensor((0.05, 0.05, 0.01, 0.1, 0.1, 0.2))
      pos = pos + pose[:, :3]
      quat = quat_mul(quat_from_euler_xyz(*pose[:, 3:].unbind(-1)), quat)
      vel = vel + noise[:, 6:12] * vel.new_tensor(
        [high for _, high in VELOCITY_RANGE.values()]
      )
      limits = self.robot.data.soft_joint_pos_limits[env_ids][:, self.joint_ids]
      joints = (joints + 0.1 * noise[:, 12:]).clamp(limits[..., 0], limits[..., 1])
    self.robot.write_joint_state_to_sim(
      joints, joint_vel, joint_ids=self.joint_ids, env_ids=env_ids
    )
    self.robot.write_root_link_pose_to_sim(torch.cat((pos, quat), dim=-1), env_ids)
    self.robot.write_root_com_velocity_to_sim(vel, env_ids)

  def _update_metrics(self) -> None:
    self.metrics["clip_progress"] = (self.time_steps - self.start_frames) / (
      self.last_frames - self.start_frames
    )

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    if env_ids is None:
      self.time_steps.copy_(
        torch.where(self.just_reset, self.time_steps, self.next_frames)
      )
      self.episode_age += ~self.just_reset
      self.just_reset.zero_()
    else:
      self.just_reset[env_ids] = False

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    pos, quat, _, _ = self.sample_bodies(self.time_steps, self.clip_ids)
    robot_pos = self.robot_body_pos_w[:, :1]
    yaw = quat_mul(
      heading_quat(self.robot_body_quat_w[:, 0]), quat_inv(heading_quat(quat[:, 0]))
    )
    aligned = robot_pos + quat_apply(yaw[:, None].expand_as(quat), pos - pos[:, :1])
    for row in visualizer.get_env_indices(self.num_envs):
      for name, point in zip(TRACKED_BODIES, aligned[row].cpu().numpy(), strict=True):
        visualizer.add_sphere(
          center=point,
          radius=0.025,
          color=(1.0, 0.45, 0.1, 0.85),
          label=f"ref_local_{row}_{name}",
        )
