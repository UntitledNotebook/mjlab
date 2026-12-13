"""Pre-step capture, recurrent ordering, distributed moments, and resume."""

import json
import runpy
import statistics
import sys
from copy import deepcopy
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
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
  population_moments,
  rank_mean,
  zero_participation,
)
from mjlab.tasks.blind_tracking.sources import load_source
from mjlab.tasks.blind_tracking.staged import (
  BlindDagger,
  EpisodeJitter,
  StagedTraining,
  TrainingPhase,
  blind_phase,
  configure_staged_parameters,
  oracle_probability,
  rollout_action,
  training_phase,
)
from mjlab.tasks.blind_tracking.targets import hierarchical_loss


def runner(task, arm="hybrid", steps=4, teacher_geometry=False, **options):
  cfg = make_env_cfg(
    task,
    arm,
    dr=False,
    noise=False,
    jitter=False,
    teacher_geometry=teacher_geometry,
    t0_preview=options.get("t0_preview", "none"),
  )
  cfg.scene.num_envs = 8
  device = get_test_device()
  wrapper = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=device))
  rl_cfg = make_runner_cfg(BlindOptions(arm, task == FULL_TASK, **options))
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


MOE_TRANSITION = {"actor": True, "critic": True, "optimizer": False, "iteration": True}


def test_moe_stage_cli(monkeypatch):
  script = Path(__file__).parents[1] / "scripts/blind_tracking/train.py"
  parse = runpy.run_path(str(script))["parse_args"]
  base = [
    str(script),
    FULL_TASK,
    "--budget",
    "confirm",
    "--arm",
    "moe-t1",
    "--resume",
    "warm.pt",
    "--moe-stage",
    "ppo",
  ]
  extra = ["--extra-updates", "20"]
  for flags in (
    [],
    [*extra, "--teacher", "teacher.pt"],
    [*extra, "--arm", "staged"],
    [*extra, "--moe-stage", "warm", "--teacher", "teacher.pt"],
    [*extra, "--moe-stage", "anchor"],
    [*extra, "--graft", "dual"],
    [*extra, "--staged-trunk-lr-scale", "1"],
    [*extra, "--phase-jitter", "episode"],
    [*extra, "--recipe", "oracle-dagger"],
  ):
    monkeypatch.setattr(sys, "argv", base + flags)
    with pytest.raises(SystemExit):
      parse()
  geometry = ["--global-envs", "512", "--steps", "192", "--epochs", "2"]
  monkeypatch.setattr(sys, "argv", base + extra + geometry)
  args = parse()
  assert args.stop_on_stall and args.entropy_coef is None
  assert (args.global_envs, args.steps, args.epochs) == (512, 192, 2)
  monkeypatch.setattr(
    sys, "argv", base + extra + ["--moe-stage", "anchor", "--teacher", "teacher.pt"]
  )
  assert parse().anchor_grad_cap == 0.30


@pytest.fixture
def warm_checkpoint(synthetic_motion, tmp_path):  # noqa: F811
  trainer = runner(FULL_TASK, "moe-t1", moe_stage="warm", moe_updates=1)
  alg = trainer.blind_algorithm
  parent = deepcopy(alg.save())
  parent["completed_updates"] = 1875
  parent["infos"] = {"env_state": {}}
  alg.load(parent, MOE_TRANSITION, strict=True)
  assert not alg.adapt_actor_normalizer and not alg.use_clipped_value_loss
  assert not any(p.requires_grad for p in alg.blind_actor.parameters())
  collect(trainer)
  assert alg.storage.distribution_params is not None
  assert not torch.equal(alg.storage.actions, alg.storage.distribution_params[0])
  target = alg.storage.returns.double()
  residual = alg.storage.values.double() - target
  expected = 1 - residual.var(correction=0) / target.var(correction=0).clamp_min(1e-12)
  metrics = alg.update()
  assert metrics["critic_pre_ev"] == pytest.approx(float(expected))
  assert metrics["critic_pre_mse"] == pytest.approx(float(residual.square().mean()))
  assert alg.blind_critic.normalizer.count == 32
  assert not alg.actor_optimizer.state and alg.polish_updates == 0
  assert alg.lr_decay is None
  assert alg.critic_optimizer.state[alg.value_parameters[0]]["step"] == 4
  for key, value in alg.blind_actor.state_dict().items():
    if key == "distribution.std_param":
      assert torch.equal(value, torch.full_like(value, 0.15))
    else:
      assert torch.equal(value, parent["actor_state_dict"][key])
  path = tmp_path / "warm.pt"
  trainer.save_atomic(path, {})
  trainer.env.close()
  return path


def test_moe_warm_resume_and_unclipped_value_loss(warm_checkpoint):
  trainer = runner(
    FULL_TASK, "moe-t1", moe_stage="warm", moe_updates=1, init_action_std=0.22
  )
  alg = trainer.blind_algorithm
  trainer.load(str(warm_checkpoint), map_location=trainer.device)
  assert (alg.blind_actor.distribution.std_param == 0.15).all()
  collect(trainer)
  # An almost perfect fit far from the old prediction isolates value clipping.
  rows = next(alg.blocks())
  with torch.no_grad():
    value = alg.blind_critic(alg.storage.observations[:, rows])
    alg.storage.values[:, rows] = value + 10
    alg.storage.returns[:, rows] = value + 1
  assert float(alg._critic_step(rows)) == pytest.approx(1.0)
  trainer.env.close()


def test_moe_warm_inherits_dagger_label_stats(synthetic_motion):  # noqa: F811
  trainer = runner(FULL_TASK, "moe-t1", moe_stage="warm", moe_updates=1)
  alg = trainer.blind_algorithm
  parent = deepcopy(alg.save())
  scale = torch.linspace(0.3, 1.7, 29, device=trainer.device)
  parent["infos"] = {"ranks": [{"label_stats": {"std": scale, "count": 100}}]}
  alg.load(parent, MOE_TRANSITION, strict=True)
  stats = alg.save()["warm_stage_meta"]["label_stats"]
  assert torch.equal(stats["std"], scale) and stats["count"] == 100
  trainer.env.close()


def test_moe_ppo_warm_critic_fresh_actor_and_rollback(warm_checkpoint):
  trainer = runner(FULL_TASK, "moe-t1", moe_stage="ppo", moe_updates=20)
  alg = trainer.blind_algorithm
  trainer.load(str(warm_checkpoint), MOE_TRANSITION, map_location=trainer.device)
  assert alg.lr_decay == (1876, 20, 3e-6, 1e-6)
  assert alg.use_clipped_value_loss and not alg.adapt_actor_normalizer
  assert not alg.actor_optimizer.state and len(alg.actor_optimizer.param_groups) == 1
  assert alg.critic_optimizer.state[alg.value_parameters[0]]["step"] == 4
  assert sum(p.numel() for p in alg.actor_parameters if p.requires_grad) == 5410618
  assert all(p.requires_grad for p in alg.blind_actor.parameters())
  collect(trainer)
  assert alg.update()["accepted_epochs"] == 1
  before = deepcopy(alg.blind_actor.state_dict())
  adam = deepcopy(alg.actor_optimizer.state_dict()["state"])
  std = alg.blind_actor.distribution.std_param

  @torch.no_grad()
  def out_of_bounds(*_):
    std[0], std[1] = 0.05, 0.5

  original_kl = alg._rollout_action_kl
  projected = []

  def check_projected():
    projected.append(std.detach().clone())
    return original_kl()

  alg.actor_optimizer.register_step_post_hook(out_of_bounds)
  alg._rollout_action_kl = check_projected
  collect(trainer)
  metrics = alg.update()
  assert len(projected) == 2 and projected[0][0] == 0.12 and projected[0][1] == 0.30
  assert metrics["std_bound_hits"] >= 8 and metrics["rejected_epochs"] == 1
  assert metrics["proposed_kl"] > 0.020 and metrics["accepted_kl"] < 1e-6
  torch.testing.assert_close(alg.blind_actor.state_dict(), before, atol=0, rtol=0)
  torch.testing.assert_close(
    alg.actor_optimizer.state_dict()["state"], adam, atol=0, rtol=0
  )
  alg.apply_lr_ceiling()
  assert alg.learning_rate == alg.actor_lr_max == 1.5e-6
  for streak in (2, 3):
    collect(trainer)
    result = alg.update()
    assert result["zero_accept_streak"] == streak
    assert result["learning_gate_failed"] == int(streak == 3)
    assert alg.learning_rate == 1e-6
  trainer.env.close()


@pytest.mark.parametrize("inherited", [False, True])
def test_moe_anchor_scale_calibration_cap_and_resume(warm_checkpoint, inherited):
  trainer = runner(
    FULL_TASK, "moe-t1", teacher_geometry=True, moe_stage="anchor", moe_updates=3
  )
  alg = trainer.blind_algorithm
  warm = torch.load(warm_checkpoint, map_location=trainer.device, weights_only=True)
  scale = torch.linspace(0.2, 2.0, 29, device=trainer.device)
  if inherited:
    warm["warm_stage_meta"]["label_stats"] = {"std": scale, "count": 100}
  alg.load(warm, MOE_TRANSITION, strict=True)
  teacher = BlindActor(BlindOptions("t0", True)).to(trainer.device).eval()
  alg.anchor_teacher = teacher.requires_grad_(False)
  calls = []
  teacher.register_forward_hook(lambda _, inputs, y: calls.append(y))
  assert "geometry" not in alg.data
  assert all(p is not alg.blind_actor.distribution.std_param for p in alg.mean_params)
  collect(trainer)
  labels = torch.stack(calls)
  assert alg.last_obs is not None and "geometry" not in alg.last_obs
  assert torch.equal(labels, alg.anchor_labels) and not labels.requires_grad
  if not inherited:
    scale = labels.double().std(dim=(0, 1), correction=0).float()
  ratios = []
  original = alg._anchor_gradients

  def record(rows, mean, policy):
    loss, p, i, cosine = original(rows, mean, policy)
    ratios.append(float(p / (i + 1e-8)))
    return loss, p, i, cosine

  alg._anchor_gradients = record
  metrics = alg.update()
  assert len(ratios) == 8
  assert metrics["anchor_lambda0"] == pytest.approx(
    min(16, 0.2 * statistics.median(ratios[:4]))
  )
  assert 0 < metrics["g_weighted_ratio_max"] <= 0.300001
  assert alg.label_stats_source == ("checkpoint" if inherited else "first_rollout_t0")
  torch.testing.assert_close(alg.label_stats["std"], scale, rtol=0, atol=0)
  assert metrics["label_count"] == (100 if inherited else 32)
  saved = deepcopy(alg.save())
  alg.anchor_lambda0 = None
  alg.label_stats.clear()
  alg.polish_updates = 0
  alg.actor_optimizer.state.clear()
  alg.load(saved, None, strict=True)
  assert alg.actor_optimizer.state and alg.polish_updates == 1
  assert alg.anchor_weight_sched == pytest.approx(metrics["anchor_lambda0"] / 2)
  assert torch.equal(alg.label_stats["std"], scale)
  # Force the per-minibatch cap on the next rollout, independent of initialization.
  alg.anchor_lambda0 = 1e6
  collect(trainer)
  capped = alg.update()
  assert capped["anchor_cap_frac"] == 1.0
  assert capped["g_weighted_ratio"] == pytest.approx(0.30, abs=1e-5)
  assert len(ratios) == 12
  assert alg.anchor_weight_sched == 0
  calls.clear()
  collect(trainer)
  tail = alg.update()
  assert not calls and len(ratios) == 12
  assert tail["imitation_weight"] == tail["g_weighted_ratio"] == 0
  trainer.env.close()


@pytest.mark.parametrize("mode", ["short-control", "long"])
@pytest.mark.usefixtures("synthetic_motion")
def test_preview_exact_graft_and_teacher_round_trip(mode, tmp_path):
  parent = runner(EXCERPT_TASK, "t0")
  base = parent.blind_algorithm
  norm = base.core.geometry_normalizer
  norm.mean.uniform_(-1, 1)
  norm.std.uniform_(0.1, 2)
  saved = base.save()
  saved.pop("t0_preview")
  trainer = runner(EXCERPT_TASK, "t0", t0_preview=mode, ppo_kl_limit=0.02)
  alg = trainer.blind_algorithm
  alg.load(saved, {"actor": True, "critic": True}, strict=True)
  core = alg.core
  assert not alg.adapt_actor_normalizer
  assert core.preview_projection.weight.shape == (1024, 504)
  assert core.preview_projection.bias is None
  raw = torch.randn(8, 93, device=trainer.device)
  ref = torch.randn(8, 1764, device=trainer.device)
  stats = slice(756 if mode == "short-control" else 1008, 1260)
  repeat = 1 if mode == "short-control" else 2
  expected = (ref[:, 1260:] - norm.mean[stats].repeat(repeat)) / (
    norm.std[stats].repeat(repeat) + norm.epsilon
  )
  torch.testing.assert_close(core.normalized_preview(ref), expected)
  baseline = base.core.step(raw, base.core.initial(raw), ref[:, :1260])[0]
  action = core.step(raw, core.initial(raw), ref)[0]
  assert torch.equal(action, baseline)
  action.square().sum().backward()
  grad = core.preview_projection.weight.grad
  assert grad is not None and all(g.norm() > 0 for g in grad.chunk(2))
  collect(trainer)
  assert alg.update()["accepted_kl"] <= 0.02
  assert torch.equal(core.geometry_normalizer.mean, norm.mean)
  # Even if the guard rejected the proposal, exercise a nonzero saved preview.
  nn.init.normal_(core.preview_projection.weight, std=0.001)
  trainer.save(str(tmp_path / "final.pt"), {"global_transitions": 24})
  motion_id = {"sha256": "test", "clips": [{"sha256": str(i)} for i in range(9)]}
  manifest = dict(
    task=EXCERPT_TASK,
    arm="t0",
    motion=motion_id,
    seed=44,
    options=asdict(alg.options),
    cli={"recipe": "ppo"},
    global_transitions=32,
  )
  (tmp_path / "run_manifest.json").write_text(json.dumps(manifest))
  teacher, source = load_source(
    str(tmp_path), "t0", EXCERPT_TASK, trainer.device, motion_id
  )
  assert source["t0_preview"] == mode
  assert source["global_transitions"] == 24
  prediction = core.step(raw, core.initial(raw), ref)[0]
  assert not torch.equal(baseline, prediction)
  obs = TensorDict({"actor": raw, "geometry": ref}, batch_size=[8])
  assert torch.equal(prediction, teacher(obs))
  parent.env.close()
  trainer.env.close()


@pytest.mark.usefixtures("synthetic_motion")
def test_cosine_continuation_owns_lr_without_kl_guard():
  trainer = runner(EXCERPT_TASK, "t0", actor_lr=3e-5, actor_lr_end=1e-6)
  alg = trainer.blind_algorithm
  alg.schedule = "adaptive"
  alg.desired_kl = 1e-12
  alg.start_lr_decay(32)
  alg.apply_lr_ceiling()
  collect(trainer)
  alg.update()
  assert alg.learning_rate == pytest.approx(3e-5)
  trainer.env.close()


@pytest.mark.usefixtures("synthetic_motion")
def test_continuation_decay_preserves_rollback_on_resume():
  trainer = runner(
    EXCERPT_TASK,
    "t0",
    actor_lr=1e-5,
    actor_lr_max=1e-5,
    actor_lr_end=1e-6,
    ppo_kl_limit=0.02,
  )
  alg = trainer.blind_algorithm
  alg.completed_updates = 1875
  alg.start_lr_decay(32)
  for update in range(16):
    alg.completed_updates = 1875 + update
    alg.apply_lr_ceiling()
    assert alg.learning_rate == pytest.approx(1e-5)
  alg.completed_updates += 1
  alg._rollback(alg._actor_snapshot())
  assert alg.learning_rate == pytest.approx(5e-6)
  saved = deepcopy(alg.save())
  alg.lr_decay = None
  alg.load(saved, None, strict=True)
  for step in range(17, 33):
    alg.completed_updates = 1875 + step - 1
    alg.apply_lr_ceiling()
    alg._set_learning_rate(1e-5)
    assert alg.learning_rate <= 5e-6
    if step == 24:
      assert alg.learning_rate == pytest.approx(5e-6)
  assert alg.learning_rate == pytest.approx(1e-6)
  trainer.env.close()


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
  count, mean, _, variance = population_moments(data[:1] if rank == 0 else data[1:])
  assert count == 6
  torch.testing.assert_close(mean, data.mean(0))
  torch.testing.assert_close(variance, data.var(0, correction=0))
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
  critic_step = alg.critic_optimizer.state[critic]["step"].clone()
  alg.begin_staged_ppo()
  assert not alg.actor_optimizer.state
  assert torch.equal(alg.critic_optimizer.state[critic]["step"], critic_step)
  assert alg.learning_rate == 1e-5
  assert alg.actor_optimizer.param_groups[1]["lr"] == pytest.approx(1e-6)
  std = alg.blind_actor.distribution.std_param
  torch.testing.assert_close(std, torch.full_like(std, 0.2))
  collect(trainer)
  metrics = alg.update()
  assert metrics["preupdate_mean_action_drift"] < 1e-5
  assert metrics["accepted_kl"] <= 0.02
  collect(trainer)
  assert alg.update()["accepted_kl"] <= 0.02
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


def rollback_worker(rank: int, url: str):
  torch.set_num_threads(1)
  dist.init_process_group(
    "gloo", rank=rank, world_size=2, init_method=url, timeout=timedelta(seconds=60)
  )
  torch.manual_seed(21 + rank)
  obs = TensorDict(
    {
      "actor": torch.randn(4, 93),
      "geometry": torch.randn(4, 1260),
      "critic": torch.randn(4, 874),
      "aux_targets": TensorDict(
        {
          "indices": torch.zeros(4, 4, dtype=torch.long),
          "physical": torch.zeros(4, 52),
        },
        batch_size=[4],
      ),
    },
    batch_size=[4],
  )
  env = Mock(num_envs=4, num_actions=29)
  env.cfg.seed = 12
  alg = BlindAuxPPO(
    obs,
    env,
    BlindOptions(
      "t0",
      actor_lr=1e-5,
      actor_lr_max=1e-5,
      critic_lr=3e-4,
      ppo_kl_limit=0.02,
      freeze_actor_normalizer=True,
    ),
    3,
    device="cpu",
    num_learning_epochs=2,
    num_mini_batches=2,
    multi_gpu_cfg={"global_rank": rank, "world_size": 2},
  )
  alg.broadcast_parameters()

  def rollout():
    with torch.no_grad():
      for step in range(3):
        alg.act(obs)
        done = torch.arange(4) == step
        alg.process_env_step(obs, torch.randn(4), done, {})
      alg.compute_returns(obs)

  rollout()
  assert alg.update()["accepted_epochs"] == 2
  rollout()
  before = deepcopy(alg.blind_actor.state_dict())
  moments = deepcopy(alg.actor_optimizer.state_dict()["state"])
  critic = alg.value_parameters[0]
  original = critic.detach().clone()
  steps = alg.critic_optimizer.state[critic]["step"].item()
  calls = 0

  def overshoot(*_):
    nonlocal calls
    calls += 1
    # Only one rank sees an oversized proposal. Both must roll back.
    if rank == 1 and calls == 2:
      with torch.no_grad():
        alg.core.trunk[-1].get_parameter("bias").add_(1)
        alg.core.geometry_normalizer.mean.add_(0.01)
        alg.core.normalizer.pending.fill_(1)

  alg.actor_optimizer.register_step_post_hook(overshoot)
  metrics = alg.update()
  assert calls == 2 and metrics["rollback_count"] == 1
  assert metrics["accepted_epochs"] == 0 and metrics["proposed_kl"] > 1
  assert metrics["accepted_kl"] < 1e-9 and metrics["actor_l2_delta"] == 0
  assert alg.learning_rate == 5e-6
  assert not alg.core.normalizer.pending.any()
  assert not alg.core.geometry_normalizer.count
  torch.testing.assert_close(alg.blind_actor.state_dict(), before, rtol=0, atol=0)
  torch.testing.assert_close(
    alg.actor_optimizer.state_dict()["state"], moments, rtol=0, atol=0
  )
  assert not torch.equal(critic, original)
  assert alg.critic_optimizer.state[critic]["step"].item() == steps + 4
  for param in alg.actor_parameters + alg.value_parameters:
    assert torch.equal(param, rank_mean(param.detach().clone()))
  dist.destroy_process_group()


def test_distributed_epoch_rollback(tmp_path):
  spawn(rollback_worker, args=((tmp_path / "rollback").as_uri(),), nprocs=2, join=True)


def test_jitter_distribution_subset_reset_and_rng():
  jitter = EpisodeJitter(100000, torch.device("cpu"), 678)
  freq = (jitter.offset + 5).bincount() / 100000
  expected = torch.tensor([30, 30, 25, 35, 60, 550, 90, 50, 40, 45, 45]) / 1000
  torch.testing.assert_close(freq, expected, atol=0.004, rtol=0)
  saved = jitter.state_dict()
  other = EpisodeJitter(100000, torch.device("cpu"), 99)
  other.load_state_dict(saved)
  done = torch.arange(100000) % 3 == 0
  jitter.reset(done)
  other.reset(done)
  assert torch.equal(jitter.offset, other.offset)
  assert torch.equal(jitter.offset[~done], saved["offset"][~done])
  assert not torch.equal(jitter.offset[done], saved["offset"][done])


@torch.no_grad()
def test_jitter_affects_only_student_and_survives_cut(synthetic_motion):  # noqa: F811
  trainer = runner(EXCERPT_TASK, "moe-t1", steps=1, teacher_geometry=True)
  alg = trainer.blind_algorithm
  teacher = BlindActor(BlindOptions("t0")).to(trainer.device)
  supervisor = StagedTraining(alg, teacher, None, 34, phase_jitter="episode")
  assert supervisor.jitter is not None
  obs = trainer.env.get_observations()
  offset = supervisor.jitter.offset
  offset[:] = offset.new_tensor([-3, 2, -1, 4, -5, 1, -1, 2])
  original = offset.clone()
  ref = observation(obs, "reference")
  ref[:, 1] = ref.new_tensor([0, 1499, 0, 500, 32, 1, 499, 400])
  before = obs.clone()
  for _ in range(2):
    expected, *_ = teacher.core.step(
      observation(obs, "actor"),
      teacher.state or teacher.core.initial(observation(obs, "actor")),
      teacher.reference(obs),
    )
    action = supervisor.collect_action(obs, 0)
    torch.testing.assert_close(supervisor.labels[0], expected)
    done = torch.zeros_like(offset)
    alg.process_env_step(obs, done.float(), done, {})
    supervisor.reset(done)
    shifted = observation(alg.data, "reference")[0]
    assert torch.equal(shifted[:, 1], (ref[:, 1] + original).clamp(0, 1499))
    assert torch.equal(shifted[:, [0, 2]], ref[:, [0, 2]])
    for key in ("critic", "geometry", ("aux_targets", "indices")):
      assert torch.equal(observation(alg.data, key)[0], observation(before, key))
    assert torch.equal(ref, observation(before, "reference"))
    replayed = torch.cat([alg.replay(rows)[0][0] for rows in alg.blocks()])
    torch.testing.assert_close(replayed, action, atol=1e-5, rtol=1e-5)
    assert torch.equal(offset, original)
    alg.storage.clear()
  trainer.env.close()


def test_auxiliary_data_is_not_in_model_observation_groups():
  cfg = make_runner_cfg(BlindOptions())
  sample = TensorDict({"actor": torch.zeros(2, 93)}, batch_size=[2])
  assert sample["actor"].shape[-1] == 93
  assert cfg.obs_groups == {"actor": ("actor",), "critic": ("critic",)}


def test_legacy_combined_adam_restores_both_groups(synthetic_motion):  # noqa: F811
  trainer = runner(EXCERPT_TASK, "t0")
  alg = trainer.blind_algorithm
  legacy = torch.optim.Adam(alg.actor_parameters + alg.value_parameters, lr=2e-5)
  for param in (alg.actor_parameters[0], alg.value_parameters[0]):
    param.grad = torch.ones_like(param)
  legacy.step()
  checkpoint = alg.save()
  del checkpoint["critic_optimizer_state_dict"], checkpoint["guard"]
  checkpoint["optimizer_state_dict"] = legacy.state_dict()
  alg.load(checkpoint, None, strict=True)
  for optimizer, param in (
    (alg.actor_optimizer, alg.actor_parameters[0]),
    (alg.critic_optimizer, alg.value_parameters[0]),
  ):
    assert optimizer.param_groups[0]["lr"] == 2e-5
    torch.testing.assert_close(optimizer.state[param], legacy.state[param])
  trainer.env.close()


def test_staged_auxiliary_weight_caps_shared_gradients(synthetic_motion):  # noqa: F811
  trainer = runner(EXCERPT_TASK, "staged")
  alg = trainer.blind_algorithm
  alg.options.aux_grad_cap = True
  main = alg.core.gru.get_parameter("weight_ih_l0").sum()
  assert alg.grad_weight(main, -10 * main) == pytest.approx(0.03)
  assert alg.last_grad_metrics["g_cos"] == pytest.approx(-1, abs=1e-5)
  assert alg.grad_weight(main, main) == pytest.approx(0.1)
  trainer.env.close()


@pytest.mark.parametrize("residual", (False, True))
def test_blind_dagger_schedule(residual):
  phases = [blind_phase(i, 100, residual) for i in range(100)]
  assert phases.count(TrainingPhase.CALIBRATION) == 10
  assert phases.count(TrainingPhase.MIXED_DAGGER) == (0 if residual else 30)
  assert phases.count(TrainingPhase.STUDENT_DAGGER) == (80 if residual else 50)
  assert phases.count(TrainingPhase.PPO) == 10


def test_graft_phase_boundaries():
  phases = [blind_phase(i, 125, False, graft=True) for i in range(125)]
  assert phases.count(TrainingPhase.CALIBRATION) == 32
  assert phases.count(TrainingPhase.STUDENT_DAGGER) == 53
  assert phases.count(TrainingPhase.PPO) == 40


@pytest.mark.usefixtures("synthetic_motion")
def test_tick_only_macro_targets_and_independent_horizons():
  trainer = runner(EXCERPT_TASK, "phys-future", graft="selective", steps=7)
  alg = trainer.blind_algorithm
  assert alg.ref_targets is not None and alg.slow_targets is not None
  assert alg.ref_targets.offsets.tolist() == [1, 2, 4, 8, 16]
  assert alg.slow_targets.kinematics.offsets.tolist() == [1, 4, 8, 16]
  assert alg.slow_targets.navigation.offsets.tolist() == [50, 100]
  ticks = torch.arange(7, device=trainer.device)
  indices = torch.stack(
    (ticks % 2, 1493 + ticks, torch.full_like(ticks, 1500), ticks), -1
  )
  slow = torch.randn(7, 128, device=trainer.device, requires_grad=True)
  physical = torch.zeros(7, 52, device=trainer.device)
  physical[ticks % 5 != 0] = torch.nan
  loss = alg.aux.memory_loss(slow, physical, indices, alg.slow_targets)
  loss.backward()
  assert slow.grad is not None
  assert torch.equal(slow.grad.norm(dim=-1) > 0, ticks % 5 == 0)
  assert torch.isfinite(loss)
  assert (
    alg.aux.memory_loss(slow[1:4], physical[1:4], indices[1:4], alg.slow_targets) == 0
  )
  trainer.env.close()


@pytest.mark.usefixtures("synthetic_motion")
@pytest.mark.parametrize("arm", ("staged", "reset-moe", "mem-selective"))
def test_memory_dagger_parent_freeze_and_guarded_polish(arm):
  graft = None if arm.startswith("mem-") else "odom"
  trainer = runner(
    EXCERPT_TASK,
    arm,
    steps=7,
    teacher_geometry=True,
    blind_dagger=True,
    graft=graft,
    aux_grad_cap=True,
    freeze_odometer=bool(graft),
  )
  alg, env = trainer.blind_algorithm, trainer.env
  teacher = BlindActor(BlindOptions("t0")).to(trainer.device).requires_grad_(False)
  parent = BlindActor(BlindOptions(arm)).to(trainer.device) if graft else None
  sup = BlindDagger(alg, teacher, 10, 12, parent)
  encoder = alg.core.memory.chunk_encoder[0].get_parameter("weight")
  before = encoder.detach().clone()
  for phase in (TrainingPhase.CALIBRATION, TrainingPhase.STUDENT_DAGGER):
    sup.restart()
    obs, _ = env.reset()
    with torch.no_grad():
      for _ in range(7):
        action = sup.collect_action(obs, sup.probability(0))
        obs, reward, done, extras = env.step(action)
        alg.process_env_step(obs, reward, done, extras)
        sup.reset(done)
      alg.compute_returns(obs)
    metrics = sup.update(phase)
    assert metrics["aux"] > 0 and not torch.equal(before, encoder)
    if graft and phase == TrainingPhase.CALIBRATION:
      assert sup.check_graft() == 0
      assert alg.odom_optimizer is None
  if graft:
    assert alg.core.graft_projection.weight.count_nonzero() > 0
  alg.begin_staged_ppo()
  sup.restart()
  env.reset()
  collect(trainer)
  assert alg.update()["accepted_kl"] <= 0.02
  if parent:
    for k, v in parent.core.state_dict().items():
      assert torch.equal(v, alg.core.state_dict()[k])
  trainer.env.close()


@torch.no_grad()
def test_episode_mixing_persists_across_cuts(synthetic_motion):  # noqa: F811
  trainer = runner(
    EXCERPT_TASK, "blind", steps=2, teacher_geometry=True, blind_dagger=True
  )
  alg = trainer.blind_algorithm
  teacher = BlindActor(BlindOptions("t0")).to(trainer.device).requires_grad_(False)
  wrong = BlindActor(BlindOptions("moe-t1")).to(trainer.device)
  with pytest.raises(ValueError, match="T0"):
    BlindDagger(alg, wrong, 100, 17)
  sup = BlindDagger(alg, teacher, 100, 17)
  assert sup.probability(9) == 1 and sup.probability(10) == 0.5
  assert sup.probability(39) == sup.probability(40) == 0
  obs = trainer.env.get_observations()
  done = torch.zeros(8, dtype=torch.bool, device=trainer.device)
  for _ in range(2):
    action = sup.collect_action(obs, 1.0)
    torch.testing.assert_close(action, sup.labels[alg.storage.step])
    alg.process_env_step(obs, done.float(), done, {})
    sup.reset(done)
  rng = sup.rng.get_state()
  alg.storage.clear()
  sup.collect_action(obs, 0.0)
  assert sup.mixing.all()
  assert torch.equal(rng, sup.rng.get_state())
  done[::2] = True
  alg.process_env_step(obs, done.float(), done, {})
  sup.reset(done)
  action = sup.collect_action(obs, 0.0)
  assert torch.equal(sup.mixing, ~done)
  params = alg.transition.distribution_params
  assert params is not None
  assert torch.equal(action[done], params[0][done])
  assert torch.equal(action[~done], sup.labels[1, ~done])
  sup.restart()
  assert not sup.mixing.any() and not teacher.state and not alg.blind_actor.state
  trainer.env.close()


@pytest.mark.parametrize("arm", ("blind", "reset-residual"))
@pytest.mark.usefixtures("synthetic_motion")
def test_blind_dagger_learning_checkpoint_and_polish(arm, tmp_path):
  residual = arm == "reset-residual"
  trainer = runner(
    EXCERPT_TASK,
    arm,
    steps=3,
    teacher_geometry=True,
    blind_dagger=True,
    blind_aux=residual,
    aux_grad_cap=residual,
  )
  alg, env = trainer.blind_algorithm, trainer.env
  teacher = BlindActor(BlindOptions("t0")).to(trainer.device).requires_grad_(False)
  source = (
    BlindActor(BlindOptions("reset-moe")).to(trainer.device) if residual else None
  )
  sup = BlindDagger(alg, teacher, 10, 71, source)
  frozen = {k: v.clone() for k, v in source.core.state_dict().items()} if source else {}
  for iteration in (0, 8):
    alg.completed_updates = iteration
    phase = blind_phase(iteration, 10, residual)
    sup.restart()
    obs, _ = env.reset()
    with torch.no_grad():
      for step in range(3):
        x = observation(obs, "actor")
        target = teacher.core.step(
          x, teacher.state or teacher.core.initial(x), observation(obs, "geometry")
        )[0]
        action = sup.collect_action(obs, sup.probability(iteration))
        assert torch.equal(sup.labels[step], target)
        if residual and iteration == 0:
          assert torch.equal(action, alg.parent_actions[step])
        obs, reward, done, extras = env.step(action)
        alg.process_env_step(obs, reward, done, extras)
        sup.reset(done)
      if sup.warm_critic():
        alg.compute_returns(obs)
    metrics = sup.update(phase)
    assert alg.storage.step == 0
    if iteration:
      assert metrics["gru_imitation_grad"] > 0
      assert metrics["critic_warmup_loss"] > 0
      assert not sup.assisted.any()
    if residual:
      assert torch.equal(alg.core.residual_scale, sup.label_stats.std.clamp_min(0.05))
  assert sup.label_stats.count == 24
  path = tmp_path / "pre_ppo.pt"
  trainer.save_dagger_stage(path, {"blind_dagger": sup.state_dict()})
  assert path.is_file() and (tmp_path / "pre_ppo_actor.pt").is_file()
  old = deepcopy(sup.label_stats.state_dict())
  sup.label_stats.std.zero_()
  info = trainer.load(str(path), map_location=trainer.device)
  sup.load_state_dict(info["blind_dagger"])
  torch.testing.assert_close(old, sup.label_stats.state_dict(), atol=0, rtol=0)
  alg.begin_staged_ppo()
  assert alg.learning_rate == (1e-5 if residual else 3e-5)
  assert not alg.actor_optimizer.state and alg.critic_optimizer.state
  assert not alg.adapt_actor_normalizer
  sup.restart()
  env.reset()
  collect(trainer)
  polish = alg.update()
  assert polish["accepted_kl"] <= 0.02
  assert polish["preupdate_ratio_max_error"] < 1e-3
  assert polish["preupdate_mean_action_drift"] < 1e-5
  for k, value in frozen.items():
    assert torch.equal(value, alg.core.state_dict()[k])
  env.close()
