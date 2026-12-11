"""Pre-step capture, recurrent ordering, distributed moments, and resume."""

from dataclasses import asdict
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from conftest import get_test_device
from rsl_rl.modules import GaussianDistribution
from tensordict import TensorDict
from test_blind_tracking_env import synthetic_motion  # noqa: F401
from torch import nn
from torch.distributed import distributed_c10d as dist
from torch.multiprocessing.spawn import spawn

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
from mjlab.tasks.blind_tracking import rl as blind_rl
from mjlab.tasks.blind_tracking.env_cfg import EXCERPT_TASK, FULL_TASK, make_env_cfg
from mjlab.tasks.blind_tracking.mdp import motion
from mjlab.tasks.blind_tracking.policy import (
  FrozenRolloutNormalizer,
  HierarchicalHead,
  PolicyCore,
)
from mjlab.tasks.blind_tracking.rl import (
  BlindAuxPPO,
  BlindOptions,
  BlindTrackingRunner,
  gaussian_log_prob,
  make_runner_cfg,
  observation,
  padded_gru,
  rank_mean,
  zero_participation,
)
from mjlab.tasks.blind_tracking.staged import (
  TrainingPhase,
  oracle_probability,
  rollout_action,
  training_phase,
)


def runner(task, arm="hybrid", steps=4):
  cfg = make_env_cfg(task, arm, dr=False, noise=False, jitter=False)
  cfg.scene.num_envs = 8
  device = get_test_device()
  wrapper = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=device))
  rl_cfg = make_runner_cfg(BlindOptions(arm, task == FULL_TASK))
  rl_cfg.num_steps_per_env = steps
  rl_cfg.algorithm.num_learning_epochs = 1
  return BlindTrackingRunner(wrapper, asdict(rl_cfg), device=device)


def collect(trainer):
  alg, env = trainer.blind_algorithm, trainer.env
  obs = env.get_observations()
  with torch.no_grad():
    for _ in range(alg.storage.num_transitions_per_env):
      action = alg.act(obs)
      obs, reward, dones, extras = env.step(action)
      alg.process_env_step(obs, reward, dones, extras)
    alg.compute_returns(obs)


def test_pre_step_clone_survives_terminal_auto_reset(synthetic_motion):  # noqa: F811
  trainer = runner(EXCERPT_TASK, steps=1)
  alg, env = trainer.blind_algorithm, trainer.env
  cmd = motion(env.unwrapped)
  cmd.forced_clips[:] = 5
  cmd.forced_frames[:] = 1498
  obs, _ = env.reset()
  expected = observation(obs, ("aux_targets", "indices")).clone()
  cmd.forced_clips[:] = 2
  cmd.forced_frames[:] = 0
  with torch.no_grad():
    actions = alg.act(obs)
    observation(obs, ("aux_targets", "indices")).fill_(-99)
    obs_next, rewards, done, extras = env.step(actions)
    alg.process_env_step(obs_next, rewards, done, extras)
  assert done.bool().all()
  assert (observation(obs_next, ("aux_targets", "indices"))[:, 0] == 2).all()
  torch.testing.assert_close(
    observation(alg.data, ("aux_targets", "indices"))[0], expected
  )
  env.close()


@pytest.mark.parametrize("steps", (7, 192))
def test_unpadded_recurrent_outputs_match_rectangular_order(steps):
  torch.manual_seed(14)
  gru = nn.GRU(5, 9)
  x = torch.randn(steps, 4, 5)
  initial = torch.randn(4, 9)
  dones = torch.zeros(steps, 4, 1, dtype=torch.uint8)
  dones[0, 2] = dones[1, 0] = dones[4, 1] = 1
  expected = []
  hidden = initial[None]
  for index in range(x.shape[0]):
    out, hidden = gru(x[index : index + 1], hidden)
    expected.append(out)
    hidden = hidden.masked_fill(dones[index].bool()[None], 0)
  actual = padded_gru(gru, x, dones, initial)
  torch.testing.assert_close(actual, torch.cat(expected), atol=2e-7, rtol=2e-6)


def distributed_worker(rank: int, url: str):
  torch.set_num_threads(1)
  dist.init_process_group(
    "gloo", rank=rank, world_size=2, init_method=url, timeout=timedelta(seconds=20)
  )
  normalizer = FrozenRolloutNormalizer(2)
  data = torch.arange(12, dtype=torch.float64).reshape(6, 2) + 1e5
  normalizer.accumulate(data[:1] if rank == 0 else data[1:])
  before = normalizer(data)
  assert torch.equal(before, normalizer(data))
  normalizer.commit()
  normalizer.accumulate(data[1:] if rank == 0 else data[:1])
  normalizer.commit()
  torch.testing.assert_close(normalizer.mean, data.mean(0).float())
  torch.testing.assert_close(normalizer.std, data.std(0, unbiased=False).float())
  a = nn.Parameter(torch.ones(3))
  b = nn.Parameter(torch.zeros(2))
  loss = zero_participation([a, b])
  if rank == 1:
    loss = loss + (3 * b).sum()
  loss.backward()
  assert a.grad is not None and b.grad is not None
  actual = rank_mean(torch.cat((a.grad, b.grad)))
  torch.testing.assert_close(actual, torch.tensor([0.0, 0.0, 0.0, 1.5, 1.5]))
  dist.destroy_process_group()


def test_distributed_welford_and_zero_count_participation(tmp_path):
  spawn(distributed_worker, args=((tmp_path / "gloo").as_uri(),), nprocs=2, join=True)


@pytest.mark.parametrize("task", (EXCERPT_TASK, FULL_TASK))
def test_train_resume_and_frozen_rollout_ratio(task, synthetic_motion, tmp_path):  # noqa: F811
  first = runner(task, "blind")
  alg = first.blind_algorithm
  collect(first)
  assert alg.core.normalizer.count.item() == 0
  assert alg.check_ratio(max_tol=1e-5)["preupdate_ratio_max_error"] < 1e-5
  metrics = alg.update()
  assert metrics["preupdate_ratio_max_error"] < 1e-5
  assert metrics["preupdate_mean_action_drift"] < 1e-5
  before = alg.core.normalizer.count.item()
  assert before == 8 * 4
  path = tmp_path / "resume.pt"
  first.save(str(path))
  first.env.close()
  second = runner(task, "blind")
  second.load(str(path), map_location=second.device)
  restored = second.blind_algorithm
  assert restored.completed_updates == 1
  collect(second)
  assert restored.core.normalizer.count.item() == before
  assert restored.update()["preupdate_ratio_max_error"] < 1e-5
  assert restored.completed_updates == 2
  assert restored.core.normalizer.count.item() == 2 * before
  second.env.close()


def test_ratio_guard_allows_isolated_hybrid_argmax_flip():
  ratio = torch.full((24, 4096), 1.0 + 7.8e-7)
  ratio[0, 0] = 1.3716
  mean = torch.zeros_like(ratio[..., None])
  alg = Mock()
  alg.storage = SimpleNamespace(
    actions_log_prob=torch.zeros_like(mean, dtype=torch.float64),
    actions=ratio,
    distribution_params=(mean,),
  )
  alg.blocks.return_value = [slice(i, i + 1024) for i in range(0, 4096, 1024)]
  alg.replay.side_effect = lambda rows: (mean[:, rows], None)
  alg._ratio.side_effect = lambda actions, mean, rows: ratio[:, rows]
  alg.is_multi_gpu = False
  alg.core.arm = "hybrid"
  metrics = BlindAuxPPO.check_ratio(alg)
  assert metrics["preupdate_ratio_max_error"] == pytest.approx(0.3716)
  assert metrics["preupdate_ratio_gt_1e3_frac"] == pytest.approx(1 / ratio.numel())
  assert metrics["preupdate_ratio_mean_error"] < 5e-6
  with pytest.raises(RuntimeError, match="strict max"):
    BlindAuxPPO.check_ratio(alg, max_tol=1e-5)
  ratio[0, :200] = 1.1
  assert BlindAuxPPO.check_ratio(alg)["preupdate_ratio_gt_1e3_frac"] > 2e-3
  ratio[:, :250] = 1.1
  with pytest.raises(RuntimeError, match="fraction above"):
    BlindAuxPPO.check_ratio(alg)
  ratio.fill_(1)
  ratio[0, 0] = torch.nan
  with pytest.raises(RuntimeError, match="max error inf"):
    BlindAuxPPO.check_ratio(alg)


def test_ratio_guard_tolerates_small_std_but_rejects_corruption():
  old_mean = torch.zeros(2, 8, 29)
  std = torch.full((29,), 0.1)
  actions = torch.full_like(old_mean, 0.1)
  log_prob = gaussian_log_prob(actions, old_mean, std).unsqueeze(-1)
  mean = old_mean + 4e-6
  alg = Mock()
  alg.core.arm = "t0-latent"
  alg.is_multi_gpu = False
  alg.blind_actor.distribution = GaussianDistribution(29, init_std=0.1)
  alg.storage = SimpleNamespace(
    actions_log_prob=log_prob, actions=actions, distribution_params=(old_mean, std)
  )
  alg.blocks.return_value = [slice(0, 4), slice(4, 8)]
  alg.replay.side_effect = lambda rows: (mean[:, rows], None)
  alg._ratio.side_effect = lambda actions, mean, rows: BlindAuxPPO._ratio(
    alg, actions, mean, rows
  )

  metrics = BlindAuxPPO.check_ratio(alg)
  assert metrics["preupdate_mean_action_drift"] == pytest.approx(4e-6)
  assert metrics["preupdate_ratio_mean_error"] > 1e-3
  with pytest.raises(RuntimeError, match="strict max"):
    BlindAuxPPO.check_ratio(alg, max_tol=1e-5)

  old_mean.fill_(0.006)
  with pytest.raises(RuntimeError, match="mean action drift"):
    BlindAuxPPO.check_ratio(alg)
  old_mean.zero_()
  log_prob.add_(0.1)
  with pytest.raises(RuntimeError, match="mean error"):
    BlindAuxPPO.check_ratio(alg)
  log_prob[0, 0] = torch.inf
  with pytest.raises(RuntimeError, match="max error inf"):
    BlindAuxPPO.check_ratio(alg)


def test_hierarchical_decode_compares_joint_modes_across_seconds(monkeypatch):
  head = HierarchicalHead(30)
  seconds = torch.full((1, 30), -20.0)
  seconds[0, :2] = torch.tensor([1.0, 0.9])

  def frame_logits(hidden, clip, candidates):
    frames = torch.arange(50)
    early = 0.2 * (frames == 49)
    later = 9.0 * (frames == 0)
    return torch.where(candidates[..., None] == 1, later, early)

  monkeypatch.setattr(head, "second_logits", Mock(return_value=seconds))
  monkeypatch.setattr(head, "frame_logits", frame_logits)
  assert head.decode(torch.zeros(1, 512), torch.zeros(1, dtype=torch.long)).item() == 50


def test_staged_phase_recovers_only_after_consistent_confident_evidence(monkeypatch):
  core = PolicyCore("staged", False)
  hidden = torch.zeros(2, 512)
  state = core.initial(torch.zeros(2, 93))
  state["frame"].fill_(40)
  state["calls"].fill_(10)
  observations = [torch.full((2,), frame) for frame in range(91, 96)]
  confidence = torch.tensor([0.5, 0.1])
  monkeypatch.setattr(
    core.hierarchy,
    "phase_mode",
    Mock(side_effect=[(x, confidence) for x in observations]),
  )
  for frame in range(41, 45):
    _, predicted = core._staged_coordinates(hidden, state)
    assert predicted.tolist() == [frame, frame]
  _, predicted = core._staged_coordinates(hidden, state)
  assert predicted.tolist() == [45.5, 45.0]
  reset = core.reset_state(state, torch.tensor([True, False]))
  assert reset["phase_evidence"].tolist() == [0, 5]


def test_staged_replay_uses_matching_gru_steps_with_resets(
  synthetic_motion,  # noqa: F811
  monkeypatch,
):
  trainer = runner(EXCERPT_TASK, "staged", steps=24)
  alg = trainer.blind_algorithm
  cmd = motion(trainer.env.unwrapped)
  cmd.forced_clips[:] = 4
  cmd.forced_frames[::2] = 1495
  trainer.env.reset()
  collect(trainer)
  assert alg.storage.dones.any() and not alg.storage.dones.all()
  monkeypatch.setattr(
    blind_rl, "padded_gru", Mock(side_effect=AssertionError("staged GRU was packed"))
  )
  stats = alg.check_ratio(max_tol=1e-5)
  assert stats["preupdate_mean_action_drift"] < 1e-6
  trainer.env.close()


def test_staged_budget_keeps_teacher_out_of_on_policy_ppo():
  phases = [training_phase(i, 625) for i in range(625)]
  assert [phases.count(phase) for phase in TrainingPhase] == [125, 125, 125, 250]
  assert oracle_probability(phases[125], 125, 625) == 0.5
  assert oracle_probability(phases[249], 249, 625) == 0.0
  assert all(
    oracle_probability(phase, i, 625) == 0.0
    for i, phase in enumerate(phases)
    if phase == TrainingPhase.PPO
  )
  alg, supervisor = Mock(), Mock()
  obs = TensorDict({"actor": torch.zeros(2, 93)}, [2])
  assert rollout_action(alg, supervisor, TrainingPhase.PPO, obs, 0.0) is (
    alg.act.return_value
  )
  alg.act.assert_called_once_with(obs)
  supervisor.collect_action.assert_not_called()


def test_auxiliary_data_is_not_in_model_observation_groups():
  cfg = make_runner_cfg(BlindOptions())
  sample = TensorDict({"actor": torch.zeros(2, 93)}, batch_size=[2])
  assert sample["actor"].shape[-1] == 93
  assert cfg.obs_groups == {"actor": ("actor",), "critic": ("critic",)}
