"""Slow-clock, eviction replay, odometry and rectangular-block invariants."""

from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from test_blind_tracking_env import synthetic_motion  # noqa: F401
from test_blind_tracking_ppo import runner
from torch import nn

from mjlab.tasks.blind_tracking.env_cfg import FULL_TASK
from mjlab.tasks.blind_tracking.memory import NO_EVICTION, SlowMemory
from mjlab.tasks.blind_tracking.motion import DEFAULT_MOTION_FILE
from mjlab.tasks.blind_tracking.odometry import (
  Odometer,
  gyro_half_step,
  heading_step,
  tilt_from_gravity,
  wrap,
)
from mjlab.tasks.blind_tracking.policy import PolicyCore
from mjlab.tasks.scaletrack.motion import _motion_entries
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_from_euler_xyz, quat_mul


def test_slow_phase_carries_across_all_modulo_five_cuts():
  memory = SlowMemory("dual")
  sample = torch.randn(2, 93)
  state = memory.initial(sample)
  outputs = []
  for step in range(12):
    _, out, state, _ = memory(sample + 0.1 * step, sample, state)
    state = {name: value.clone() for name, value in state.items()}
    outputs.append(out)
  for step in range(1, 12):
    assert torch.equal(outputs[step], outputs[step - 1]) == (step % 5 != 0)
  assert state["slow_age"].tolist() == [12, 12]


@torch.no_grad()
def test_selective_eviction_is_replayed_without_mutating_snapshot():
  memory = SlowMemory("selective")
  x = torch.randn(3, 93)
  state = memory.initial(x)
  state["slow_age"][:] = 325
  state["bank_valid"][:] = True
  state["bank_ticks"][:] = torch.arange(64)
  state["bank_scores"][:, :20] = 10.0
  state["bank_scores"][:, 20:] = 0.05
  state["bank"].normal_()
  snapshot = {k: v.clone() for k, v in state.items()}
  _, out, live, slot = memory(x, x, state)
  assert (slot >= 20).all() and (slot != NO_EVICTION).all()
  _, repeated, replay, chosen = memory(x, x, state, replay=slot)
  assert torch.equal(out, repeated) and torch.equal(slot, chosen)
  for name in snapshot:
    assert torch.equal(state[name], snapshot[name])
    assert torch.equal(live[name], replay[name])
  # An invalid recent tail has nothing to promote, including tied empty slots.
  state["bank_valid"][:, 19] = False
  _, _, _, empty = memory(x, x, state)
  assert (empty == NO_EVICTION).all()


def test_two_half_step_heading_on_tilted_flight():
  torch.manual_seed(73)
  angles = torch.randn(32, 2) * 0.45
  tilt = quat_from_euler_xyz(angles[:, 0], angles[:, 1], torch.zeros(32))
  gravity = quat_apply_inverse(tilt, torch.tensor([0.0, 0.0, -1.0]).expand(32, -1))
  gyro_a = 0.9 * torch.randn(32, 3)
  gyro_b = 0.9 * torch.randn(32, 3)
  expected = quat_mul(quat_mul(tilt, gyro_half_step(gyro_a)), gyro_half_step(gyro_b))
  w, x, y, z = expected.unbind(-1)
  yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
  actual = heading_step(tilt_from_gravity(gravity), gyro_a, gyro_b)
  torch.testing.assert_close(actual, yaw, atol=1e-6, rtol=1e-5)

  odom = Odometer()
  contact_logits = odom.contacts[-1]
  assert isinstance(contact_logits, nn.Linear) and contact_logits.bias is not None
  nn.init.zeros_(contact_logits.weight)
  nn.init.constant_(contact_logits.bias, -100)
  raw = torch.zeros(2, 93)
  raw[:, :3] = gravity[:2]
  state = odom.initial(raw)
  _, state = odom(raw, state)
  assert torch.count_nonzero(state["odom_pose"]) == 0
  state["odom_dxy"][:, 0] = 0.2
  _, state = odom(raw, state)
  torch.testing.assert_close(state["odom_pose"][:, 0], torch.full((2,), 0.2))


def test_archive_heading_integration_if_available():
  manifest = Path(DEFAULT_MOTION_FILE)
  if not manifest.is_file():
    pytest.skip("The nine recordings are local, gitignored data")
  errors = []
  for path, _ in _motion_entries(manifest).values():
    with np.load(path) as data:
      quat = torch.from_numpy(data["body_quat_w"][:, 0]).double()
      gyro_world = torch.from_numpy(data["body_ang_vel_w"][:, 0]).double()
    gyro = quat_apply_inverse(quat, gyro_world)
    gravity = quat_apply_inverse(quat, quat.new_tensor([0, 0, -1]).expand_as(gyro))
    delta = heading_step(tilt_from_gravity(gravity[:-1]), gyro[:-1], gyro[1:])
    w, x, y, z = quat.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    errors.append(float(wrap(delta.sum() - (yaw[-1] - yaw[0])).abs()))
  assert max(errors) < 0.05


def test_ppo_gradients_stop_at_odometry_state():
  core = PolicyCore("mem-odom", True)
  observations = torch.zeros(3, 93)
  observations[:, 2] = -1
  state = core.initial(observations)
  action, _, _, state, _ = core.step(observations, state, observations[:, :0])
  for _ in range(5):
    action, _, _, state, _ = core.step(observations, state, observations[:, :0])
  action.square().mean().backward()
  assert core.memory.fast[0].weight.grad is not None
  assert not state["odom_pose"].requires_grad
  assert all(parameter.grad is None for parameter in core.memory.odometer.parameters())


@torch.no_grad()
def test_lazy_replay_matches_live_state_and_keeps_bank_immutable(synthetic_motion):  # noqa: F811
  trainer = runner(FULL_TASK, "mem-fifo", steps=29)
  alg = trainer.blind_algorithm
  device = trainer.env.device
  raw = torch.randn(29, 8, 93, device=device)
  raw[..., 2] -= 1
  dones = torch.zeros(29, 8, 1, dtype=torch.uint8, device=device)
  dones[3, 0] = dones[11, 2] = dones[18, 7] = 1
  core = alg.core
  state = core.initial(raw[0])
  state["slow_age"][:] = torch.arange(8, device=device)
  snapshot = {name: x.clone() for name, x in state.items()}
  expected, decisions = [], []
  for t, frame in enumerate(raw):
    mean, _, _, state, slot = core.step(frame, state, frame[:, :0])
    expected.append(mean)
    decisions.append(slot)
    state = core.reset_state(state, dones[t])
  obs = TensorDict({"actor": raw}, batch_size=[29, 8])
  replayed = []
  slots = torch.stack(decisions)
  for start in range(0, 8, 2):
    rows = slice(start, start + 2)
    initial = {key: value[rows] for key, value in snapshot.items()}
    mean, _ = alg.replay_block(
      cast(TensorDict, obs[:, rows]), dones[:, rows], initial, slots[:, rows]
    )
    replayed.append(mean)
  torch.testing.assert_close(
    torch.cat(replayed, 1), torch.stack(expected), atol=2e-6, rtol=1e-5
  )
  assert torch.count_nonzero(snapshot["bank"]) == 0
  trainer.env.close()
