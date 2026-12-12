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
from mjlab.tasks.blind_tracking.events import (
  EventSampler,
  Jump,
  JumpEntries,
  find_jumps,
  grounded_frames,
)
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


@pytest.mark.parametrize("mode,added", [("short-control", [4, 8]), ("long", [16, 24])])
@pytest.mark.usefixtures("synthetic_motion")
def test_privileged_preview_only_changes_teacher_geometry(mode, added):
  cfg = make_env_cfg(
    EXCERPT_TASK,
    "moe-t1",
    dr=False,
    noise=False,
    jitter=False,
    teacher_geometry=True,
    t0_preview=mode,
  )
  cfg.scene.num_envs = 4
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  obs, _ = env.reset()
  cmd = mdp.motion(env)
  assert cmd.actor_offsets.tolist() == [0, 1, 2, 4, 8, *added]
  for name, width in (("actor", 93), ("critic", 3281), ("reference", 3)):
    tensor = obs[name]
    assert isinstance(tensor, torch.Tensor) and tensor.shape == (4, width)
  geometry = obs["geometry"]
  assert isinstance(geometry, torch.Tensor) and geometry.shape == (4, 1764)
  cmd.actor_offsets = cmd.actor_offsets[:5]
  parent = mdp.aligned_future_geometry(env)
  assert torch.equal(parent, geometry[:, :1260])
  if mode == "short-control":
    assert torch.equal(parent[:, -504:], geometry[:, 1260:])
  env.close()
  with pytest.raises(ValueError, match="T0"):
    make_env_cfg(EXCERPT_TASK, "blind", t0_preview=mode)


def test_jump_entries_attribute_overlapping_landmarks_by_source():
  entries = JumpEntries(
    [Jump(0, 100, True, 100), Jump(0, 135, False, 100)], torch.tensor([500, 500])
  )
  counts = entries.count(
    torch.tensor([0, 0, 0, 0, 1]),
    torch.tensor([65, 100, 130, 200, 100]),
    torch.tensor([0, 1, 2, 3, 1]),
  )
  assert counts[0].tolist() == torch.eye(4, dtype=torch.long).tolist()
  assert counts[1, 1, 0] == counts[1].sum() == 1
  assert entries.records(counts)[-1]["source"] == "uniform"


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


def test_event_sampler_sources_and_resume(synthetic_motion):
  library = motion_module.MotionLibrary("", "cpu", pool_size_mib=None)
  pos = library.data["body_pos_w"]
  for clip, offset in enumerate(library.starts.tolist()):
    if clip not in (4, 8):
      pos[offset + 300 : offset + 303, 0, 2] = 1.25
      pos[offset + 900, 0, 2] = 1.17
  events = find_jumps(library)
  assert len(events) == 14 and events[0].peak == 300
  assert grounded_frames(library).all()
  sampler = EventSampler(library, 128)
  clips = torch.randint(9, (100000,), generator=torch.Generator().manual_seed(12))
  torch.testing.assert_close(
    clips.bincount() / len(clips), torch.full((9,), 1 / 9), rtol=0, atol=0.004
  )
  # Before any failures, dynamic requests have to become uniform.
  sampler.sample(clips[:1000])
  assert not sampler.sources[1, :, 3].any()
  sampler.sources.zero_()
  sampler.record(torch.arange(9), torch.full((9,), 1500), torch.ones(9).bool())
  saved = sampler.state_dict()
  frames, source = sampler.sample_with_source(clips)
  assert ((frames >= 0) & (frames < library.lengths[clips] - 50)).all()
  assert not frames[source == 0].any()
  requested, realized = sampler.sources
  assert torch.equal(source.bincount(), realized.sum(0))
  torch.testing.assert_close(
    requested.sum(0) / len(clips),
    torch.tensor([0.25, 0.375, 0.25, 0.125]),
    atol=0.005,
    rtol=0,
  )
  assert torch.equal(requested[:, 3], realized[:, 3])
  assert not realized[[4, 8], 2].any()
  mask = (clips != 4) & (clips != 8)
  assert realized[:, 2].sum() == requested[[0, 1, 2, 3, 5, 6, 7], 2].sum()
  # Subtract the expected uniform background inside the two approach windows.
  background = (realized[:, 1].sum() - realized[[4, 8], 1].sum()) * 66 / 2204
  high = ((frames >= 200) & (frames <= 265) & mask).sum() - background
  low = ((frames >= 800) & (frames <= 865) & mask).sum() - background
  assert float(high / low) == pytest.approx(2, abs=0.12)
  assert ((frames >= 1375) & (frames <= 1450)).sum() >= requested[:, 3].sum()
  sampler.load_state_dict(saved)
  assert torch.equal(sampler.sample(clips)[0], frames)


def test_failure_ring_wrap_grounding_and_early_fallback(synthetic_motion):
  library = motion_module.MotionLibrary("", "cpu", pool_size_mib=None)
  pos = library.data["body_pos_w"]
  pos[170:200, (3, 6), 2] = 1.0
  pos[300, 0, 2] = 1.25
  pos[379, 0, 2] = 1.21
  pos[459, 0, 2] = 1.18
  assert [jump.chain_start for jump in find_jumps(library)] == [300, 300, 459]
  sampler = EventSampler(library, 73)
  frames = torch.arange(601)
  sampler.record(torch.zeros_like(frames), frames, frames < 600)
  assert sampler.head[0] == 88 and sampler.count[0] == 512
  assert torch.equal(sampler.ring[0].roll(-88), torch.arange(88, 600))
  left, count = sampler.windows[0, 250]
  ground = sampler.ground[0, left : left + count]
  assert ground[0] == 125 and ground[-1] == 200
  assert not ((ground >= 170) & (ground < 200)).any()
  sampler.record(torch.tensor([1]), torch.tensor([28]), torch.tensor([True]))
  sampler.sample(torch.ones(2000, dtype=torch.long))
  assert sampler.sources[0, 1, 3] > 0 and sampler.sources[1, 1, 3] == 0


def test_event_failures_are_current_finite_unforced_frames(synthetic_motion):
  cfg = make_env_cfg(FULL_TASK, sampler="event-hard", dr=False, jitter=False)
  cfg.scene.num_envs = 4
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  env.reset()
  cmd = mdp.motion(env)
  assert cmd.events is not None
  cmd.clip_ids.zero_()
  cmd.start_frames[:] = cmd.start_frames.new_tensor([0, 200, 20, 30])
  cmd.time_steps[:] = cmd.time_steps.new_tensor([55, 250, 34, 85])
  cmd.forced_clips[2] = 0
  err = cmd.get_step_errors()
  err["root_height"].fill_(0.4)
  err["root_height"][3] = torch.inf
  mdp.tracking_failed(env)
  assert cmd.events.count[0] == 2
  assert cmd.events.ring[0, :2].tolist() == [55, 250]
  env.close()
