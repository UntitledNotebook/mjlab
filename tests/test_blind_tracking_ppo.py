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
  STAGED_WARMUP_STEPS,
  FrozenRolloutNormalizer,
  HierarchicalHead,
  PolicyCore,
)
from mjlab.tasks.blind_tracking.rl import (
  BlindActor,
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
  StagedTraining,
  TrainingPhase,
  configure_staged_parameters,
  oracle_probability,
  rollout_action,
  training_phase,
)
from mjlab.tasks.blind_tracking.targets import hierarchical_loss


def runner(task, arm="hybrid", steps=4, teacher_geometry=False):
  cfg = make_env_cfg(
    task, arm, dr=False, noise=False, jitter=False, teacher_geometry=teacher_geometry
  )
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


def test_hierarchy_changes_feature_response_with_clip_and_second():
  head = HierarchicalHead(30)
  h = torch.randn(2, 512)
  clips = torch.tensor([0, 3])
  seconds = torch.tensor([[2, 7], [2, 7]])
  pair = h[:, None].expand(-1, 2, -1)

  by_clip = head.second_logits(pair, clips)
  clip_response = by_clip[1] - by_clip[0]
  assert not torch.allclose(clip_response[0], clip_response[1])

  by_second = head.frame_logits(pair, clips[:1], seconds)
  frame_response = by_second[1] - by_second[0]
  assert not torch.allclose(frame_response[0], frame_response[1])
  direct = head.frame_logits(h, clips[:1], seconds[:, 0])
  torch.testing.assert_close(by_second[:, 0], direct)


def test_legacy_staged_checkpoint_keeps_its_linear_head():
  saved = BlindActor(BlindOptions("staged", hierarchy_nonlinear=False))
  checkpoint = {"actor_state_dict": saved.state_dict()}
  options = BlindOptions("staged")
  options.match_checkpoint_hierarchy(checkpoint)
  assert not options.hierarchy_nonlinear
  BlindActor(options).load_state_dict(checkpoint["actor_state_dict"])


def test_staged_phase_recovers_only_after_consistent_confident_evidence(monkeypatch):
  core = PolicyCore("staged", False)
  hidden = torch.zeros(2, 512)
  state = core.initial(torch.zeros(2, 93))
  state["frame"].fill_(40)
  state["calls"].fill_(STAGED_WARMUP_STEPS)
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


@pytest.mark.parametrize(("frame", "first_mass"), ((49, 0.75), (50, 0.25)))
def test_staged_hierarchy_normalizes_soft_neighbors_across_second_boundary(
  frame,
  first_mass,
  monkeypatch,
):
  head = HierarchicalHead(30)
  heads = torch.zeros(1, 30)
  heads[0, 0] = 1.0
  monkeypatch.setattr(head, "second_logits", Mock(return_value=heads))
  monkeypatch.setattr(head, "clip", nn.Linear(512, 9, bias=False))
  monkeypatch.setattr(head, "frame_logits", Mock(return_value=torch.zeros(1, 3, 50)))
  probabilities = heads.log_softmax(-1)[0]
  expected = (
    2
    - (first_mass * probabilities[0] + (1 - first_mass) * probabilities[1])
    / torch.tensor(30.0).log()
  )
  actual = hierarchical_loss(
    head, torch.zeros(1, 512), torch.tensor([[0, frame, 1500, 3]]), staged=True
  )
  torch.testing.assert_close(actual, expected)


def test_staged_supervision_preserves_controller_and_warms_ppo(
  synthetic_motion,  # noqa: F811
  tmp_path,
  monkeypatch,
):
  trainer = runner(EXCERPT_TASK, "staged", teacher_geometry=True)
  alg, env = trainer.blind_algorithm, trainer.env
  teacher = BlindActor(BlindOptions("t0")).to(env.device).eval().requires_grad_(False)
  oracle = (
    BlindActor(BlindOptions("moe-t1")).to(env.device).eval().requires_grad_(False)
  )
  monkeypatch.setattr(
    teacher, "forward", Mock(side_effect=AssertionError("T0 supplied a staged label"))
  )
  supervisor = StagedTraining(alg, teacher, oracle, seed=12)
  names = ("experts", "expert_projection", "trunk", "normalizer")
  for name in names:
    getattr(alg.core, name).load_state_dict(getattr(oracle.core, name).state_dict())
  gru_input = alg.core.gru.get_parameter("weight_ih_l0")
  critic = alg.value_parameters[0]

  def snapshot():
    return [
      value.clone()
      for name in names
      for value in getattr(alg.core, name).state_dict().values()
    ]

  control = snapshot()
  for phase in (
    TrainingPhase.CALIBRATION,
    TrainingPhase.MIXED_DAGGER,
    TrainingPhase.STUDENT_DAGGER,
  ):
    configure_staged_parameters(alg, phase)
    residual = alg.core.residual.weight.detach().clone()
    gru = gru_input.detach().clone()
    old_critic = critic.detach().clone()
    obs = env.get_observations()
    probability = {
      TrainingPhase.CALIBRATION: 1.0,
      TrainingPhase.MIXED_DAGGER: 0.5,
      TrainingPhase.STUDENT_DAGGER: 0.0,
    }[phase]
    with torch.no_grad():
      for step in range(alg.storage.num_transitions_per_env):
        x = observation(obs, "actor")
        expected, *_ = oracle.core.step(
          x, oracle.state or oracle.core.initial(x), oracle.reference(obs)
        )
        action = supervisor.collect_action(obs, probability)
        torch.testing.assert_close(supervisor.labels[step], expected, rtol=0, atol=0)
        if phase == TrainingPhase.CALIBRATION:
          torch.testing.assert_close(action, expected, rtol=0, atol=0)
        obs, rewards, dones, extras = env.step(action)
        alg.process_env_step(obs, rewards, dones, extras)
        supervisor.reset(dones)
      if phase == TrainingPhase.STUDENT_DAGGER:
        alg.compute_returns(obs)
    if phase != TrainingPhase.CALIBRATION:
      mean, _ = alg.replay(next(alg.blocks()), detach_residual=True)
      assert all(
        grad is None
        for grad in torch.autograd.grad(
          mean.sum(), tuple(alg.core.gru.parameters()), allow_unused=True
        )
      )
    metrics = supervisor.update(phase)
    assert "bayes_emission_loss" in metrics
    assert (metrics["imitation"] == 0.0) == (phase == TrainingPhase.CALIBRATION)
    assert not torch.equal(gru_input, gru)
    for before, after in zip(control, snapshot(), strict=True):
      torch.testing.assert_close(before, after, rtol=0, atol=0)
    assert torch.equal(alg.core.residual.weight, residual) == (
      phase == TrainingPhase.CALIBRATION
    )
    assert torch.equal(critic, old_critic) == (phase != TrainingPhase.STUDENT_DAGGER)

  configure_staged_parameters(alg, TrainingPhase.PPO)
  critic_step = alg.optimizer.state[critic]["step"].clone()
  alg.begin_staged_ppo()
  assert alg.optimizer.state.keys() <= set(alg.value_parameters)
  assert torch.equal(alg.optimizer.state[critic]["step"], critic_step)
  assert alg.learning_rate == 3e-4
  assert alg.optimizer.param_groups[1]["lr"] == pytest.approx(3e-5)
  std = alg.blind_actor.distribution.std_param
  torch.testing.assert_close(std, torch.full_like(std, 0.2))
  collect(trainer)
  metrics = alg.update()
  assert metrics["preupdate_mean_action_drift"] < 1e-5
  assert metrics["staged_handoff_kl"] <= 2 * alg.desired_kl
  collect(trainer)
  assert "staged_handoff_kl" not in alg.update()
  path = tmp_path / "staged-ppo.pt"
  trainer.save(str(path))
  trainer.load(str(path), map_location=trainer.device)
  assert alg.staged_ppo_started and len(alg.optimizer.param_groups) == 2
  assert alg.optimizer.param_groups[1]["lr"] == pytest.approx(
    alg.learning_rate * alg.options.staged_trunk_lr_scale
  )
  alg.options.staged_trunk_lr_scale = 0.0
  trainer.load(str(path), map_location=trainer.device)
  configure_staged_parameters(alg, TrainingPhase.PPO)
  assert alg.optimizer.param_groups[1]["lr"] == 0
  assert not any(p.requires_grad for p in alg.core.trunk.parameters())
  env.close()


def test_oracle_dagger_without_oracle_uses_t0_labels():
  alg = Mock()
  student = torch.zeros(2, 29)
  label = torch.ones_like(student)
  alg.storage.actions = student.unsqueeze(0)
  alg.storage.step = 0
  alg.transition.distribution_params = (student, None)
  teacher = Mock(return_value=label)
  supervisor = StagedTraining(alg, teacher, None, seed=12)
  obs = TensorDict({"actor": torch.zeros(2, 93)}, batch_size=[2])
  torch.testing.assert_close(supervisor.collect_action(obs, 0.0), student)
  torch.testing.assert_close(supervisor.labels[0], label)
  teacher.assert_called_once_with(obs)


def test_staged_handoff_backtracks_only_actor(synthetic_motion):  # noqa: F811
  trainer = runner(EXCERPT_TASK, "staged")
  alg = trainer.blind_algorithm
  configure_staged_parameters(alg, TrainingPhase.PPO)
  alg.begin_staged_ppo()
  collect(trainer)
  bias = alg.core.trunk[-1].get_parameter("bias")
  before = bias.detach().clone()
  critic = alg.value_parameters[0]
  old_critic = critic.detach().clone()
  with torch.no_grad():
    bias.add_(0.2)
  accepted, proposed, retries = alg._bound_handoff_step([bias], [before], 0.0)
  assert proposed > 1 and retries > 0
  assert 0 < accepted <= 2 * alg.desired_kl
  assert accepted == pytest.approx(alg._rollout_action_kl())
  assert not torch.equal(bias, before)
  torch.testing.assert_close(critic, old_critic, rtol=0, atol=0)
  trainer.env.close()


def test_auxiliary_data_is_not_in_model_observation_groups():
  cfg = make_runner_cfg(BlindOptions())
  sample = TensorDict({"actor": torch.zeros(2, 93)}, batch_size=[2])
  assert sample["actor"].shape[-1] == 93
  assert cfg.obs_groups == {"actor": ("actor",), "critic": ("critic",)}
