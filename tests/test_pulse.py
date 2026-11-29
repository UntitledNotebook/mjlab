"""Behavioral regression tests for PULSE distillation."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.pulse.model import OBS_GROUPS, PulseModel, PulseModelCfg, load_motor
from mjlab.tasks.pulse.runner import PulseRunner, PulseRunnerCfg
from mjlab.tasks.scaletrack.policy import HumanoidTransformer, ScaleTrackModel


@pytest.fixture
def pulse_system(tmp_path: Path):
  torch.manual_seed(7)
  obs = TensorDict(
    {
      "actor": torch.randn(2, 3, 64),
      "action": torch.randn(2, 3, 29),
      "actor_task": torch.randn(2, 6, 267),
    },
    batch_size=[2],
  )
  obs["actor_task"][..., -14:] = 1
  model_cfg = PulseModelCfg(
    latent_dim=4,
    embedding_dim=16,
    num_heads=2,
    ff_dim=16,
    num_layers=1,
    prior_hidden_dims=(16,),
    decoder_hidden_dims=(16,),
  )
  model = PulseModel(obs, 29, model_cfg)
  teacher = ScaleTrackModel(
    obs,
    {"actor": list(OBS_GROUPS)},
    "actor",
    29,
    embedding_dim=model_cfg.embedding_dim,
    num_heads=model_cfg.num_heads,
    ff_dim=model_cfg.ff_dim,
    num_layers=model_cfg.num_layers,
  )
  with torch.no_grad():
    model.encoder.projection_head.weight.normal_(std=0.1)
    teacher.state_dict()["mlp.projection_head.weight"].normal_(std=0.1)

  env = MagicMock(spec=ManagerBasedRlEnv)
  env.device = "cpu"
  env.num_envs = 2

  def step(action: torch.Tensor):
    # Mirror the simulator's reuse of observation buffers.
    step_number = env.step.call_count
    obs["actor"].add_(step_number)
    obs["action"].copy_(action[:, None, :])
    terminated = torch.tensor([step_number == 1, False])
    truncated = torch.tensor([False, step_number == 2])
    return (
      dict(obs.items()),
      torch.full((2,), float("nan")),
      terminated,
      truncated,
      {"log": {}},
    )

  env.step.side_effect = step
  runner_cfg = PulseRunnerCfg(
    num_steps_per_env=2,
    batch_size=4,
    num_epochs=1,
    max_iterations=1,
    kl_anneal_start_samples=2,
    kl_anneal_end_samples=6,
  )
  runner = PulseRunner(env, model, teacher, obs, runner_cfg, tmp_path)
  return runner, model, teacher, env, obs


def test_pulse_rollout_labels_and_masks(pulse_system, monkeypatch):
  runner, model, teacher, env, obs = pulse_system
  initial_actor = obs["actor"].clone()
  student_actions = []
  model_act = model.act

  def record_student_action(obs, *, sample=True):
    action = model_act(obs, sample=sample)
    student_actions.append(action.clone())
    return action

  monkeypatch.setattr(model, "act", record_student_action)

  runner.collect_rollout()

  assert env.step.call_count == len(student_actions) == 2
  assert runner.consecutive.tolist() == [[False, False], [False, True]]
  first_rollout = runner.rollout_observations.clone()
  torch.testing.assert_close(first_rollout["actor"][1], initial_actor)
  torch.testing.assert_close(first_rollout["actor"][2], initial_actor + 1)
  for time, call in enumerate(env.step.call_args_list):
    torch.testing.assert_close(call.args[0], student_actions[time])
    with torch.no_grad():
      previous_obs = first_rollout[time + 1]
      torch.testing.assert_close(runner.teacher_actions[time], teacher(previous_obs))

  runner.collect_rollout()

  assert runner.consecutive.tolist() == [[True, False], [True, True]]
  torch.testing.assert_close(runner.rollout_observations["actor"][0], initial_actor + 1)
  torch.testing.assert_close(runner.rollout_observations["actor"][1], initial_actor + 3)
  torch.testing.assert_close(runner.rollout_observations["actor"][2], initial_actor + 6)


def test_pulse_update_and_checkpoint(pulse_system, tmp_path: Path):
  runner, model, teacher, _, obs = pulse_system
  initial_model = {key: value.clone() for key, value in model.state_dict().items()}
  initial_teacher = {key: value.clone() for key, value in teacher.state_dict().items()}

  assert runner.kl_weight == pytest.approx(0.01)
  runner.collect_rollout()
  assert runner.kl_weight == pytest.approx(0.0055)
  # Only the second transition for environment 1 has a same-episode predecessor.
  with torch.no_grad():
    means, _ = model.posterior(runner.rollout_observations[1:, 1])
    expected_smoothness = (means[1] - means[0]).square().sum().item()
  assert expected_smoothness > 0
  metrics = runner.update()

  assert set(metrics) >= {"action_loss", "kl_loss", "smoothness_loss", "loss"}
  assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
  assert metrics["smoothness_loss"] == pytest.approx(expected_smoothness)
  assert any(
    not torch.equal(value, initial_model[key])
    for key, value in model.state_dict().items()
  )
  assert not teacher.training
  assert all(param.grad is None for param in teacher.parameters())
  for key, value in teacher.state_dict().items():
    torch.testing.assert_close(value, initial_teacher[key])

  runner.save()
  checkpoint = tmp_path / "model_1.pt"
  motor = load_motor(tmp_path / "motor.pt")
  prop = obs["actor"]
  residual = torch.randn(2, 4)
  with torch.no_grad():
    expected_action = model.act(obs, sample=False)
    prior_mean, _ = model.motor.prior(prop)
    torch.testing.assert_close(motor(prop, residual), model.motor(prop, residual))
    torch.testing.assert_close(
      motor(prop, torch.zeros_like(residual)), model.motor.decode(prop, prior_mean)
    )
    next(model.motor.decoder.parameters()).add_(1)

  runner.iteration = runner.num_samples = 0
  runner.load(checkpoint)
  assert runner.iteration == 1
  assert runner.num_samples == 4
  with torch.no_grad():
    torch.testing.assert_close(model.act(obs, sample=False), expected_action)


def test_pulse_logs_scaletrack_metrics(pulse_system, tmp_path: Path):
  runner, _, _, env, _ = pulse_system
  runner.cfg.max_iterations = 3
  step = env.step.side_effect
  error_tag = "Metrics/motion/error_body_pos_g"

  def step_with_episode_metrics(action: torch.Tensor):
    obs, rewards, _, _, extras = step(action)
    step_number = env.step.call_count
    terminated = torch.full((2,), step_number == 3)
    truncated = torch.tensor([False, step_number == 4])
    if step_number in (3, 4):
      extras["log"][error_tag] = 2.0 if step_number == 3 else 4.0
    return obs, rewards, terminated, truncated, extras

  env.step.side_effect = step_with_episode_metrics
  runner.learn()

  events = EventAccumulator(str(tmp_path)).Reload()
  lengths = events.Scalars("Train/mean_episode_length")
  assert [event.step for event in lengths] == [8, 12]
  assert [event.value for event in lengths] == pytest.approx([7 / 3, 7 / 3])
  errors = events.Scalars(error_tag)
  assert [event.step for event in errors] == [8]
  assert [event.value for event in errors] == pytest.approx([3.0])


def test_short_attention_preserves_transformer_output_and_gradients():
  shapes = ((3, 64), (3, 29), (6, 267))
  original = HumanoidTransformer(*shapes, 32, 16, 2, 32, 2, mask_targets=True)
  optimized = HumanoidTransformer(
    *shapes, 32, 16, 2, 32, 2, mask_targets=True, short_attention=True
  )
  with torch.no_grad():
    original.projection_head.weight.normal_(std=0.1)
  optimized.load_state_dict(original.state_dict())
  prop, action, task = (torch.randn(3, *shape) for shape in shapes)
  task[..., -14:] = torch.randint(0, 2, task[..., -14:].shape)
  x = torch.cat((prop.flatten(1), action.flatten(1), task.flatten(1)), dim=-1)
  reference, result = original(x), optimized(x)
  torch.testing.assert_close(result, reference, atol=1e-6, rtol=1e-5)
  reference.square().mean().backward()
  result.square().mean().backward()
  for param, expected in zip(
    optimized.parameters(), original.parameters(), strict=True
  ):
    torch.testing.assert_close(param.grad, expected.grad, atol=1e-6, rtol=1e-5)
