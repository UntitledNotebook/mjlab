"""Nine-clip reference addressing and simulator observation contracts."""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from conftest import get_test_device

from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import TerminationTermCfg
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
from mjlab.tasks.blind_tracking import mdp
from mjlab.tasks.blind_tracking import motion as motion_module
from mjlab.tasks.blind_tracking.env_cfg import EXCERPT_TASK, FULL_TASK, make_env_cfg
from mjlab.tasks.blind_tracking.motion import (
  DEFAULT_MOTION_FILE,
  interpolate,
  local_errors,
)
from mjlab.tasks.blind_tracking.odometry import LegKinematics
from mjlab.tasks.blind_tracking.reset_fit import joint_defaults
from mjlab.tasks.registry import list_tasks
from mjlab.tasks.scaletrack.g1 import JOINT_NAMES, TRACKED_BODIES, robot_cfg
from mjlab.tasks.scaletrack.motion import MotionLibrary
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz, quat_mul


def neutral_model():
  model = Entity(robot_cfg()).compile()
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  joints = np.array([model.joint(name).qposadr.item() for name in JOINT_NAMES])
  return model, data, joints


@pytest.fixture
def synthetic_motion(monkeypatch):
  model, data, joints = neutral_model()
  body_ids = [model.body(name).id for name in TRACKED_BODIES]
  lengths = torch.arange(2250, 2259)
  positions = torch.from_numpy(data.xpos[body_ids].copy()).float()
  orientation = torch.from_numpy(data.xquat[body_ids].copy()).float()
  angles = torch.from_numpy(data.qpos[joints].copy()).float()

  def library(path, device, pool_size_mib):
    assert pool_size_mib is None
    n = int(lengths.sum())
    return SimpleNamespace(
      names=[f"clip-{i}" for i in range(9)],
      starts=(lengths.cumsum(0) - lengths).to(device),
      lengths=lengths.to(device),
      data={
        "body_pos_w": positions.expand(n, -1, -1).contiguous().to(device),
        "body_quat_w": orientation.expand(n, -1, -1).contiguous().to(device),
        "body_lin_vel_w": torch.zeros(n, 14, 3, device=device),
        "body_ang_vel_w": torch.zeros(n, 14, 3, device=device),
        "joint_pos": angles.expand(n, -1).contiguous().to(device),
        "joint_vel": torch.zeros(n, 29, device=device),
      },
    )

  monkeypatch.setattr(motion_module, "MotionLibrary", library)


@pytest.fixture
def blind_env(synthetic_motion):
  cfg = make_env_cfg(EXCERPT_TASK, dr=False, noise=False, jitter=False)
  cfg.scene.num_envs = 4
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  yield env
  env.close()


def test_registration_and_observation_schema(blind_env):
  assert [task for task in list_tasks() if task.startswith("Mjlab-BlindTrack9")] == [
    EXCERPT_TASK,
    FULL_TASK,
  ]
  obs, _ = blind_env.reset()
  assert obs["actor"].shape == (4, 93)
  assert obs["critic"].shape == (4, 3281)
  assert obs["aux_targets"]["indices"].dtype == torch.int64
  assert obs["aux_targets"]["physical"].shape == (4, 52)
  full = make_env_cfg(FULL_TASK)
  assert full.episode_length_s == 1e9 and "time_out" not in full.terminations
  assert len(full.rewards) == 9


def test_reset_fit_uses_simulator_joint_order_and_limits(blind_env):
  cmd = mdp.motion(blind_env)
  default, lo, hi = joint_defaults(torch.device(cmd.device))
  data = cmd.robot.data
  assert torch.equal(default, data.default_joint_pos[0, cmd.joint_ids])
  limits = data.soft_joint_pos_limits[0, cmd.joint_ids]
  assert torch.equal(torch.stack((lo, hi), 1), limits)
  observations = make_env_cfg(EXCERPT_TASK, "reset-moe", play=True).observations
  assert set(observations) == {"actor", "critic"}


def test_subset_interpolation_clamps_before_adding_clip_offset(blind_env):
  cmd = mdp.motion(blind_env)
  cmd.clip_ids[:] = cmd.clip_ids.new_tensor((2, 7, 1, 0))
  cmd.time_steps[:] = cmd.time_steps.new_tensor((0, 1498, 100, 1499))
  rows = cmd.env_ids[[3, 1]]
  frames, mask = cmd.future(rows, cmd.actor_offsets)
  assert frames.tolist()[:1] == [[1499, 1500, 1501, 1503, 1507]]
  assert mask.tolist() == [
    [True, False, False, False, False],
    [True, True, False, False, False],
  ]
  clip = cmd.clip_ids[rows]
  fields = cmd.library.data
  fields["joint_pos"][:, 0] = torch.arange(len(fields["joint_pos"]), device=cmd.device)
  sampled, _ = cmd.sample_joints(frames, clip)
  assert torch.equal(
    sampled[..., 0].long(),
    frames.minimum(cmd.last_frames[rows, None]) + cmd.start_offsets[rows, None],
  )
  starts = torch.tensor([2, 6])
  ends = torch.tensor([2, 1])
  v = torch.tensor([[-1.0, 0.5, 9.0], [-1.0, 0.5, 9.0]])
  sample = interpolate(torch.arange(9.0), v, starts, ends)
  torch.testing.assert_close(sample, torch.tensor([[2.0, 2.5, 4.0], [6.0, 6.5, 7.0]]))
  quat = torch.zeros(9, 4)
  quat[:, 0] = 1
  quat[3, 0] = -1
  actual = interpolate(quat, v, starts, ends, quaternion=True)
  torch.testing.assert_close(actual[..., 0].abs(), torch.ones_like(v))


def test_local_tracking_is_se2_invariant():
  rng = torch.Generator().manual_seed(21)
  pos = torch.randn(3, 14, 3, generator=rng)
  rot = torch.nn.functional.normalize(torch.randn(3, 14, 4, generator=rng), dim=-1)
  v = torch.randn(3, 14, 3, generator=rng)
  w = torch.randn(3, 14, 3, generator=rng)
  reference = (pos + 0.15 * v, rot, 2 * v, 0.5 * w)
  azimuth = torch.tensor([-2.0, 0.2, 1.3])[:, None].expand(-1, 14)
  yaw = quat_from_euler_xyz(
    torch.zeros_like(azimuth), torch.zeros_like(azimuth), azimuth
  )
  shift = torch.tensor([10.0, 4.0, 0.0])
  expected = local_errors(reference, (pos, rot, v, w))
  actual = local_errors(
    reference,
    (
      quat_apply(yaw, pos) + shift,
      quat_mul(yaw, rot),
      quat_apply(yaw, v),
      quat_apply(yaw, w),
    ),
  )
  for key in expected:
    torch.testing.assert_close(actual[key], expected[key], atol=3e-6, rtol=1e-5)


def test_foot_contacts_toggle_with_height(blind_env):
  _, _ = blind_env.reset()
  robot = blind_env.scene["robot"]
  pose = robot.data.root_link_pose_w.clone()
  pose[:, 2] -= 0.1
  robot.write_root_link_pose_to_sim(pose)
  blind_env.scene.write_data_to_sim()
  blind_env.sim.forward()
  blind_env.scene.update(dt=0.0)
  blind_env.sim.sense()
  assert mdp.foot_contacts(blind_env).all()
  pose[:, 2] += 1.0
  robot.write_root_link_pose_to_sim(pose)
  blind_env.scene.write_data_to_sim()
  blind_env.sim.forward()
  blind_env.scene.update(dt=0.0)
  blind_env.sim.sense()
  assert not mdp.foot_contacts(blind_env).any()


def test_leg_kinematics_matches_mujoco_sole_sites():
  model, data, joints = neutral_model()
  rng = np.random.default_rng(31)
  samples = data.qpos[joints] + rng.uniform(-0.5, 0.5, (24, 29))
  expected = []
  for q in samples:
    data.qpos[joints] = q
    mujoco.mj_forward(model, data)
    pelvis = data.body("pelvis")
    inverse = pelvis.xmat.reshape(3, 3).T
    expected.append(
      np.stack(
        [
          inverse @ (data.site(f"{side}_foot").xpos - pelvis.xpos)
          for side in ("left", "right")
        ]
      )
    )
  predicted = LegKinematics()(torch.from_numpy(samples).float()).detach().numpy()
  assert np.linalg.norm(np.asarray(expected) - predicted, axis=-1).max() < 0.001


def test_terminal_priority_and_pure_timeout(synthetic_motion):
  cfg = make_env_cfg(EXCERPT_TASK, noise=False, dr=False, jitter=False)
  cfg.scene.num_envs = 4

  def term(env):
    return torch.tensor([True, False, True, False], device=env.device)

  def timeout(env):
    return torch.tensor([True, True, False, False], device=env.device)

  cfg.terminations = {
    "tracking_failed": TerminationTermCfg(func=term),
    "timeout": TerminationTermCfg(func=timeout, time_out=True),
  }
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  wrapped = RslRlVecEnvWrapper(env)
  _, _, done, extras = wrapped.step(torch.zeros(4, 29, device=env.device))
  assert done.tolist() == [1, 1, 1, 0]
  assert extras["time_outs"].tolist() == [False, True, False, False]
  failed = term(env)
  end = torch.tensor([True, True, False, False], device=env.device)
  assert mdp.terminal_cause(failed, end, timeout(env)).tolist() == [1, 2, 1, 0]
  wrapped.close()


def test_real_manifest_order_if_available():
  path = Path(DEFAULT_MOTION_FILE)
  if not path.is_file():
    pytest.skip("The nine recordings are local, gitignored data")
  library = MotionLibrary(str(path), "cpu", pool_size_mib=None)
  assert len(library.names) == 9
  assert library.lengths.tolist() == [
    23382,
    12173,
    12173,
    24189,
    24181,
    20433,
    20425,
    17545,
    17545,
  ]
