"""Local tracking terms and the privileged observation and label schema."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch.nn import functional as F

from mjlab.envs import mdp as common
from mjlab.managers import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_conjugate,
  quat_inv,
  quat_mul,
)
from mjlab.utils.nan_guard import NanGuard

from .motion import BlindTrackingMotion, heading_quat

T0_PREVIEWS = {"none": (), "short-control": (4, 8), "long": (16, 24)}

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def motion(env: ManagerBasedRlEnv) -> BlindTrackingMotion:
  return cast(BlindTrackingMotion, env.command_manager.get_term("motion"))


def _tan_norm(quat: torch.Tensor) -> torch.Tensor:
  rot = matrix_from_quat(quat)
  return torch.cat((rot[..., 0], rot[..., 2]), dim=-1)


def aligned_future_geometry(
  env: ManagerBasedRlEnv,
  privileged: bool = False,
) -> torch.Tensor:
  """Align every horizon to the same current heading and XY, 252 values per pose.

  Optional T0 horizons extend only actor offsets. The critic keeps velocities
  and its own seven horizons regardless of the privileged policy configuration.
  """
  cmd = motion(env)
  offsets = cmd.critic_offsets if privileged else cmd.actor_offsets
  frames, _ = cmd.future(cmd.env_ids, offsets)
  ref_fut_pos, ref_fut_quat, ref_fut_lin, ref_fut_ang = cmd.sample_bodies(
    frames, cmd.clip_ids
  )
  ref_cur_pos, ref_cur_quat = ref_fut_pos[:, 0], ref_fut_quat[:, 0]

  rob_pos_local = cmd.robot_body_pos_w - env.scene.env_origins[:, None, :]
  rob_quat = cmd.robot_body_quat_w
  delta_yaw = quat_mul(
    heading_quat(rob_quat[:, 0]), quat_inv(heading_quat(ref_cur_quat[:, 0]))
  )
  num_offsets = offsets.shape[0]
  delta_yaw_bkn = delta_yaw[:, None, None, :].expand(
    -1, num_offsets, cmd.num_bodies, -1
  )

  ref_pelvis_xy0 = ref_cur_pos[:, :1].clone()
  ref_pelvis_xy0[..., 2] = 0.0
  rob_pelvis_xy0 = rob_pos_local[:, :1].clone()
  rob_pelvis_xy0[..., 2] = 0.0

  aligned_pos = rob_pelvis_xy0[:, None] + quat_apply(
    delta_yaw_bkn, ref_fut_pos - ref_pelvis_xy0[:, None]
  )
  aligned_quat = quat_mul(delta_yaw_bkn, ref_fut_quat)

  rob_root_quat = rob_quat[:, None, :1, :].expand_as(aligned_quat)
  rob_quat_bkn = rob_quat[:, None].expand_as(aligned_quat)
  root_inv = quat_inv(rob_root_quat)
  rel_rot = quat_mul(aligned_quat, quat_conjugate(rob_quat_bkn))

  features = [
    quat_apply(root_inv, aligned_pos - rob_pos_local[:, None, :1, :]),
    quat_apply(root_inv, aligned_pos - rob_pos_local[:, None]),
    _tan_norm(quat_mul(root_inv, aligned_quat)),
    _tan_norm(quat_mul(quat_mul(root_inv, rel_rot), rob_root_quat)),
  ]
  if privileged:
    aligned_lin = quat_apply(delta_yaw_bkn, ref_fut_lin)
    aligned_ang = quat_apply(delta_yaw_bkn, ref_fut_ang)
    features.extend(
      (
        quat_apply(root_inv, aligned_lin - cmd.robot_body_lin_vel_w[:, None]),
        quat_apply(root_inv, aligned_ang - cmd.robot_body_ang_vel_w[:, None]),
      )
    )
  return torch.cat([feat.flatten(2) for feat in features], dim=-1).flatten(1)


def fourier(phase: torch.Tensor, frequencies: torch.Tensor) -> torch.Tensor:
  angles = (2.0 * torch.pi) * phase * frequencies
  return torch.cat((phase, angles.sin(), angles.cos()), dim=-1)


def coordinates(env: ManagerBasedRlEnv) -> torch.Tensor:
  cmd = motion(env)
  return torch.stack((cmd.clip_ids, cmd.time_steps, cmd.last_frames), dim=-1)


def clip_phase(env: ManagerBasedRlEnv) -> torch.Tensor:
  cmd = motion(env)
  phase = (cmd.time_steps / cmd.last_frames).unsqueeze(-1)
  frequencies = 2.0 ** torch.arange(11 if cmd.cfg.full else 8, device=phase.device)
  return torch.cat((F.one_hot(cmd.clip_ids, 9), fourier(phase, frequencies)), dim=-1)


def critic_body_state(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Heading-aligned robot body poses and velocities for the privileged critic."""
  cmd = motion(env)
  pos = cmd.robot_body_pos_w - env.scene.env_origins[:, None, :]
  quat = cmd.robot_body_quat_w
  heading_inv = quat_inv(heading_quat(quat[:, 0])).unsqueeze(1).expand_as(quat)
  return torch.cat(
    (
      pos[:, 0, 2:3],
      quat_apply(heading_inv[:, 1:], pos[:, 1:] - pos[:, :1]).flatten(1),
      _tan_norm(quat_mul(heading_inv, quat)).flatten(1),
      quat_apply(heading_inv, cmd.robot_body_lin_vel_w).flatten(1),
      quat_apply(heading_inv, cmd.robot_body_ang_vel_w).flatten(1),
    ),
    dim=1,
  )


def decision_indices(env: ManagerBasedRlEnv) -> torch.Tensor:
  cmd = motion(env)
  return torch.stack(
    (cmd.clip_ids, cmd.time_steps, cmd.clip_lengths, cmd.episode_age), dim=-1
  )


def foot_contacts(env: ManagerBasedRlEnv) -> torch.Tensor:
  values = []
  for side in ("left", "right"):
    sensor = cast(ContactSensor, env.scene.sensors[f"{side}_foot_terrain"])
    data = sensor.data
    assert data.found is not None and data.force is not None
    values.append(((data.found > 0) & (data.force.norm(dim=-1) > 5)).float())
  return torch.cat(values, dim=-1)


def physical_targets(env: ManagerBasedRlEnv) -> torch.Tensor:
  cmd = motion(env)
  pos_w, quat = cmd.robot_body_pos_w, cmd.robot_body_quat_w[:, 0]
  heading = heading_quat(quat)
  v = quat_apply_inverse(heading, cmd.robot_body_lin_vel_w[:, 0])
  z = pos_w[:, 0, 2:3] - env.scene.env_origins[:, 2:3]
  rel = quat_apply_inverse(
    heading[:, None].expand(-1, 13, -1), pos_w[:, 1:] - pos_w[:, :1]
  )
  return torch.cat((v, z, rel.flatten(1), foot_contacts(env), pos_w[:, 0], quat), -1)


def proprioception(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  return torch.cat(
    (
      common.projected_gravity(env),
      common.base_ang_vel(env),
      common.joint_pos_rel(env, asset_cfg=asset_cfg, biased=False),
      0.05 * common.joint_vel_rel(env, asset_cfg=asset_cfg),
      common.last_action(env),
    ),
    dim=-1,
  )


def local_root_height(env: ManagerBasedRlEnv, std: float) -> torch.Tensor:
  return torch.exp(-motion(env).get_step_errors()["root_height"].square() / std**2)


def local_root_ori(env: ManagerBasedRlEnv, std: float) -> torch.Tensor:
  return torch.exp(-motion(env).get_step_errors()["root_tilt"].square() / std**2)


def local_body_pos(env: ManagerBasedRlEnv, std: float) -> torch.Tensor:
  return torch.exp(
    -motion(env).get_step_errors()["body_pos"].square().mean(-1) / std**2
  )


def local_body_rot(env: ManagerBasedRlEnv, std: float) -> torch.Tensor:
  return torch.exp(
    -motion(env).get_step_errors()["body_rot"].square().mean(-1) / std**2
  )


def local_body_lin_vel(env: ManagerBasedRlEnv, std: float) -> torch.Tensor:
  error = motion(env).get_step_errors()["body_lin_vel"]
  return torch.exp(-error.square().mean(-1) / std**2)


def local_body_ang_vel(env: ManagerBasedRlEnv, std: float) -> torch.Tensor:
  error = motion(env).get_step_errors()["body_ang_vel"]
  return torch.exp(-error.square().mean(-1) / std**2)


def tracking_failed(env: ManagerBasedRlEnv) -> torch.Tensor:
  cmd = motion(env)
  err = cmd.get_step_errors()
  failed = (
    (err["body_pos"].amax(-1) > 0.5)
    | (err["root_height"] > 0.30)
    | (err["root_tilt"] > 1.0)
  )
  if cmd.cfg.sampler == "hard":
    cmd.observe_rsi(failed | NanGuard.detect_nans(env.sim.data))
  elif cmd.events is not None:
    finite = (
      err["body_pos"].isfinite().all(-1)
      & err["root_height"].isfinite()
      & err["root_tilt"].isfinite()
      & ~NanGuard.detect_nans(env.sim.data)
    )
    cmd.events.record(
      cmd.clip_ids, cmd.time_steps, failed & finite & (cmd.forced_clips < 0)
    )
  return failed


def motion_end(env: ManagerBasedRlEnv) -> torch.Tensor:
  cmd = motion(env)
  return cmd.next_frames >= cmd.last_frames - 1e-4


def terminal_cause(
  failed: torch.Tensor,
  ended: torch.Tensor,
  horizon: torch.Tensor,
) -> torch.Tensor:
  """Encode the first outcome with failure taking priority over motion end."""
  return torch.where(failed, 1, torch.where(ended, 2, torch.where(horizon, 3, 0)))
