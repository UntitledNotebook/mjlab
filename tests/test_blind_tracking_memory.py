"""Slow-clock, eviction replay, odometry and rectangular-block invariants."""

from pathlib import Path
from typing import cast
from unittest.mock import Mock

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
  bounded_step,
  gyro_half_step,
  heading_step,
  odometry_loss,
  tilt_from_gravity,
  wrap,
)
from mjlab.tasks.blind_tracking.policy import PolicyCore
from mjlab.tasks.blind_tracking.targets import second_loss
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


def test_age_normalized_selection_and_rotating_coverage():
  scores = torch.full((4, 64), 8.0)
  scores[:, 19] = 2
  age = torch.full_like(scores, 300)
  age[:, 19] = 20
  valid = torch.ones_like(scores, dtype=torch.bool)
  valid[1, 45:] = False
  valid[3, 19] = False
  time = torch.tensor([300, 301, 460, 480])
  pure = SlowMemory("selective")
  assert pure._admit(scores, valid, age, time).tolist() == [20, 45, 20, 255]
  mixed = SlowMemory("selective", coverage_slots=22)
  assert mixed._admit(scores, valid, age, time).tolist() == [34, 45, 20, 255]
  assert (scores[:, 19] == 2).all()


def test_later_read_credits_previous_chunk_only_within_episode_and_segment():
  torch.manual_seed(78)
  memory = SlowMemory("selective")
  x = torch.randn(6, 2, 93, requires_grad=True)
  start = memory.initial(x[0])
  start["bank"].requires_grad_()
  start["bank_valid"][:] = True
  dones = torch.zeros(6, 2, 1, dtype=torch.bool)
  dones[4, 1] = True
  # Removing the immediate input gradient isolates the earlier writer.
  chunks = []

  def detach_last(module, args, out):
    chunks.append(out)
    return out.detach() if len(chunks) == 2 else out

  memory.chunk_encoder.register_forward_hook(detach_last)
  y = memory.replay_sequence(x, dones, start, None, None)
  y[-1].square().mean().backward()
  grad = memory.chunk_encoder[0].get_parameter("weight").grad
  assert grad is not None and grad.isfinite().all() and grad.norm() > 0
  assert x.grad is not None and x.grad[0, 0].norm() > 0
  assert x.grad[0, 1].count_nonzero() == 0
  assert start["bank"].grad is None


@torch.no_grad()
def test_partial_reset_replay_through_full_bank():
  torch.manual_seed(34)
  memory = SlowMemory("selective", coverage_slots=22)
  raw = torch.randn(427, 4, 93)
  start = state = memory.initial(raw[0])
  dones = torch.zeros(427, 4, 1, dtype=torch.bool)
  dones[3, 1] = dones[91, 2] = dones[399, 3] = True
  expected, slots = [], []
  for step, x in enumerate(raw):
    _, y, state, choice = memory(x, x, state)
    expected.append(y)
    slots.append(choice)
    state = {
      k: v.masked_fill(dones[step].reshape((-1,) + (1,) * (v.ndim - 1)), 0)
      for k, v in state.items()
    }
  actual = memory.replay_sequence(raw, dones, start, torch.stack(slots), None)
  torch.testing.assert_close(actual, torch.stack(expected), atol=3e-6, rtol=1e-5)


def test_multiscale_tags_are_bounded_detached_and_inert_at_init():
  memory = SlowMemory("odom")
  pose = torch.zeros(2, 3, requires_grad=True)
  bank = torch.randn(2, 64, 3) * 375
  bank[:, 0] = 0
  tags = memory.pose_tags(pose, bank)
  assert tags.shape == (2, 64, 20) and not tags.requires_grad
  assert tags.abs().max() <= 1
  for layer in memory.layers:
    assert isinstance(layer.pose_keys, nn.Linear)
    assert isinstance(layer.pose_values, nn.Linear)
    assert layer.pose_keys(tags).count_nonzero() == 0
    assert layer.pose_values(tags).count_nonzero() == 0


def test_multilag_displacement_gradients_and_reset_mask():
  d0 = torch.randn(32, 2)
  flight = torch.rand(32, 1)
  correction = bounded_step(d0, flight, torch.ones_like(d0)) - d0
  torch.testing.assert_close(
    correction.norm(dim=-1), 0.35 * d0.norm(dim=-1) + 0.02 * flight[:, 0]
  )
  steps = torch.zeros(3001, 2, 3, requires_grad=True)
  target = torch.zeros_like(steps)
  target[-1, 0, 0] = 1
  target[1500:, 1, 0] = 50
  done = torch.zeros(3000, 2, dtype=torch.bool)
  done[1499, 1] = True
  labels = torch.zeros_like(target[..., :2])
  loss = odometry_loss(steps.cumsum(0), target, labels, labels, done)
  loss.backward()
  assert steps.grad is not None and steps.grad[1, 0, 0] != 0
  assert steps.grad[:, 1].count_nonzero() == 0


def test_slow_second_interpolation_and_valid_tail():
  logits = torch.randn(2, 30)
  got = second_loss(logits, torch.tensor([25, 99]), torch.tensor([1500, 100]))
  logp = -logits.log_softmax(-1) / np.log(30)
  torch.testing.assert_close(got, torch.stack((logp[0, :2].mean(), logp[1, 1])))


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


@pytest.mark.parametrize("arm", ("mem-fifo", "mem-odom", "mem-dual"))
@torch.no_grad()
def test_lazy_replay_matches_live_state_and_keeps_bank_immutable(
  arm,
  synthetic_motion,  # noqa: F811
  monkeypatch,
):
  trainer = runner(FULL_TASK, arm, steps=29)
  alg = trainer.blind_algorithm
  device = trainer.env.device
  raw = torch.randn(29, 8, 93, device=device)
  raw[..., 2] -= 1
  dones = torch.zeros(29, 8, 1, dtype=torch.uint8, device=device)
  dones[3, 0] = dones[11, 2] = dones[18, 7] = 1
  core = alg.core
  state = core.initial(raw[0])
  state["slow_age"][:] = torch.arange(8, device=device)
  if arm == "mem-odom":
    for layer in core.memory.layers:
      for projection in (layer.pose_keys, layer.pose_values):
        assert isinstance(projection, nn.Linear)
        nn.init.normal_(projection.weight, std=0.1)
    state["bank_valid"][:] = True
    state["bank_scores"][:, :20] = 10
  snapshot = {name: x.clone() for name, x in state.items()}
  expected, decisions, poses = [], [], []
  for t, frame in enumerate(raw):
    mean, _, _, state, slot = core.step(frame, state, frame[:, :0])
    expected.append(mean)
    decisions.append(slot)
    if arm == "mem-odom":
      poses.append(state["odom_pose"])
    state = core.reset_state(state, dones[t])
  obs = TensorDict({"actor": raw}, batch_size=[29, 8])
  replayed = []
  slots = torch.stack(decisions)
  cached = torch.stack(poses) if arm == "mem-odom" else None
  if cached is not None:
    assert (slots != NO_EVICTION).any()
    monkeypatch.setattr(
      core.memory.odometer, "forward", Mock(side_effect=AssertionError("odom rerun"))
    )
  for start in range(0, 8, 2):
    rows = slice(start, start + 2)
    initial = {key: value[rows] for key, value in snapshot.items()}
    mean, _ = alg.replay_block(
      cast(TensorDict, obs[:, rows]),
      dones[:, rows],
      initial,
      slots[:, rows],
      odom_poses=None if cached is None else cached[:, rows],
    )
    replayed.append(mean)
  torch.testing.assert_close(
    torch.cat(replayed, 1), torch.stack(expected), atol=2e-6, rtol=1e-5
  )
  if "bank" in snapshot:
    assert torch.count_nonzero(snapshot["bank"]) == 0
  trainer.env.close()


def test_batched_odometry_matches_sequential_poses_contacts_and_gradients():
  torch.manual_seed(52)
  odom = Odometer().double()
  nn.init.normal_(odom.correction.weight, std=0.15)
  x = torch.randn(193, 4, 93, dtype=torch.float64) * 0.35
  x[..., 2] -= 1
  dones = torch.zeros(192, 4, dtype=torch.bool)
  dones[0, 1] = dones[22, 0] = dones[99, 2] = dones[-1, 3] = True
  with torch.no_grad():
    initial = odom.initial(x[0])
    for sample in x[:3]:
      _, initial = odom(sample, initial)
    initial["odom_seen"][3] = False
  state = initial
  poses, logits = [], []
  for i, frame in enumerate(x):
    contact, state = odom(frame, state)
    poses.append(state["odom_pose"])
    logits.append(contact)
    if i < dones.shape[0]:
      state = {
        name: value.masked_fill(dones[i].reshape((-1,) + (1,) * (value.ndim - 1)), 0)
        for name, value in state.items()
      }
  expected_pose, expected_logits = torch.stack(poses), torch.stack(logits)
  pose, contact = odom.training_sequence(x, initial, dones)
  torch.testing.assert_close(pose, expected_pose, atol=1e-12, rtol=1e-11)
  torch.testing.assert_close(contact, expected_logits, atol=1e-12, rtol=1e-11)
  parameters = tuple(odom.parameters())
  expected_grad = torch.autograd.grad(
    expected_pose.square().mean() + expected_logits.square().mean(), parameters
  )
  actual_grad = torch.autograd.grad(
    pose.square().mean() + contact.square().mean(), parameters
  )
  torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-10)
