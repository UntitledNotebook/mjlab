"""Standalone inference and evaluation pairing checks."""

import zipfile

import pytest
import torch
from tensordict import TensorDict

from mjlab.tasks.blind_tracking.evaluation import (
  clip_direction,
  counter_uniform,
  draw_key,
  isolated_export_check,
  make_draws,
)
from mjlab.tasks.blind_tracking.motion import validate_motions
from mjlab.tasks.blind_tracking.policy import (
  ARMS,
  ORACLES,
  PolicyCore,
  ResetEstimator,
  export_actor,
)
from mjlab.tasks.blind_tracking.reset_fit import fit_bin_ridge
from mjlab.tasks.blind_tracking.rl import BlindActor, BlindOptions, observation
from mjlab.utils.torch import configure_torch_backends


@pytest.mark.parametrize(
  ("arm", "graft"),
  [(arm, None) for arm in ARMS if arm not in (*ORACLES, "reset-moe")]
  + [
    (arm, graft)
    for arm in ("staged", "reset-moe", "blind", "phys-future")
    for graft in ("dual", "fifo", "selective", "odom")
  ],
)
@torch.no_grad()
def test_cpu_export_matches_eager_on_cpu_and_cuda(arm, graft, tmp_path):
  torch.manual_seed(68)
  coverage = 22 if graft in ("selective", "odom") else 0
  core = PolicyCore(arm, True, graft=graft, memory_coverage_slots=coverage).eval()
  if graft is not None:
    # Exercise the graft's readout in the action path.
    core.graft_projection.weight.normal_(std=0.01)
  if core.memory_mode == "odom":
    for layer in core.memory.layers:
      for projection in (layer.pose_keys, layer.pose_values):
        assert isinstance(projection, torch.nn.Linear)
        projection.weight.normal_(std=0.02)
  path = tmp_path / "actor.pt"
  export_actor(core, path)
  with zipfile.ZipFile(path) as archive:
    for entry in archive.namelist():
      if entry.endswith(".py"):
        code = archive.read(entry)
        assert b'"cpu"' not in code and b"'cpu'" not in code, entry

  history = torch.randn(12, 4, 93) * 0.08
  history[..., 2] -= 1
  devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
  cpu_actions = []
  for device_name in devices:
    device = torch.device(device_name)
    actor = torch.jit.load(str(path), map_location=device).eval()
    core.to(device)
    state = actor.init_state(4, device)
    eager_state = core.initial(history[0].to(device))
    if core.memory_mode in ("selective", "odom"):
      # Exercise periodic and adaptive admission with a populated bank.
      for initial in (state, eager_state):
        initial["slow_age"].fill_(400)
        initial["bank_valid"].fill_(True)
        initial["bank_ticks"][:] = 79 - torch.arange(64, device=device)
        initial["bank_scores"][:, 19] = 10
        initial["bank_pose"][:, 0] = 350
    for step, sensors in enumerate(history.to(device)):
      if step == 6 and graft:
        reset = torch.arange(4, device=device) % 2 == 0
        eager_state = core.reset_state(eager_state, reset)
        state = core.reset_state(state, reset)
      actual, state = actor.step(sensors, state)
      expected, _, _, eager_state, _ = core.step(sensors, eager_state, sensors[:, :0])
      torch.testing.assert_close(actual, expected, rtol=0, atol=1e-4)
      torch.testing.assert_close(state, eager_state, rtol=0, atol=1e-4)
      if device_name == "cpu":
        cpu_actions.append(actual)
      else:
        torch.testing.assert_close(actual.cpu(), cpu_actions[step], rtol=0, atol=1e-4)


@pytest.mark.parametrize("mode", ("dual", "fifo", "selective", "odom"))
def test_memory_export_buffers_do_not_add_checkpoint_keys(mode):
  core = PolicyCore(f"mem-{mode}", True)
  new_constants = {"chunk_min_ages", "bank_indices", "recent_slots", "spatial_freq"}
  buffer_names = {name.rsplit(".", 1)[-1] for name, _ in core.named_buffers()}
  expected = {"chunk_min_ages"}
  if mode != "dual":
    expected.add("bank_indices")
  if mode in ("selective", "odom"):
    expected.add("recent_slots")
  if mode == "odom":
    expected.add("spatial_freq")
  assert buffer_names & new_constants == expected
  checkpoint = core.state_dict()
  assert not new_constants.intersection(name.rsplit(".", 1)[-1] for name in checkpoint)
  PolicyCore(f"mem-{mode}", True).load_state_dict(checkpoint, strict=True)


def test_historical_four_channel_odometry_loads_strictly():
  saved = BlindActor(BlindOptions("mem-odom", True, pose_tag_dim=4)).state_dict()
  options = BlindOptions("mem-odom", True)
  options.match_checkpoint_hierarchy({"actor_state_dict": saved})
  model = BlindActor(options)
  model.load_state_dict(saved, strict=True)
  assert model.core.memory.tag_dim == 4


def test_graft_only_accepts_complete_matching_parent():
  graft = PolicyCore("blind", True, graft="selective")
  with pytest.raises(ValueError, match="matching ungrafted"):
    graft.load_graft_parent(PolicyCore("blind", False))
  parent = PolicyCore("blind", True)
  del parent.normalizer.mean
  with pytest.raises(RuntimeError, match="normalizer.mean"):
    graft.load_graft_parent(parent)


@pytest.mark.parametrize(
  "arm",
  ("blind", "hybrid", "detached", "staged", "mem-odom", "reset-moe", "reset-residual"),
)
def test_export_metadata_poison_and_causal_invariance(arm, tmp_path):
  torch.manual_seed(68)
  model = BlindActor(BlindOptions(arm, True)).eval()
  path = tmp_path / f"{arm}.pt"
  export_actor(model.core, path)
  actor = torch.jit.load(str(path), map_location="cpu")
  first_state = actor.init_state(3, torch.device("cpu"))
  second_state = actor.init_state(3, torch.device("cpu"))
  history = torch.randn(9, 3, 93) * 0.05
  history[..., 2] = -1
  next_history = history.clone()
  next_history[6:] += 0.2
  with torch.no_grad():
    for step, (x, y) in enumerate(zip(history, next_history, strict=True)):
      first_obs = TensorDict(
        {
          "actor": x,
          "reference": torch.arange(9).view(3, 3).float(),
          "critic": torch.randn(3, 3287),
        },
        batch_size=[3],
      )
      poisoned = TensorDict(
        {
          "actor": y,
          "reference": observation(first_obs, "reference").flip(0) * torch.nan,
          "critic": torch.full((3, 3287), torch.nan),
          "aux_targets": TensorDict({"physical": torch.full((3, 52), torch.nan)}, [3]),
        },
        batch_size=[3],
      )
      a, first_state = actor.step(first_obs["actor"], first_state)
      b, second_state = actor.step(poisoned["actor"], second_state)
      if step < 6:
        assert torch.equal(a, b)
        assert set(first_state) == set(second_state)
        assert all(torch.equal(first_state[k], second_state[k]) for k in first_state)
      else:
        assert not torch.equal(a, b)
  with zipfile.ZipFile(path) as archive:
    for entry in archive.namelist():
      if entry.endswith((".py", ".pkl")):
        code = archive.read(entry)
        assert b"MotionLibrary" not in code
        assert b"clip_lengths" not in code
        assert b".npz" not in code


@pytest.mark.parametrize(
  ("arm", "refine"),
  (("mem-odom", "none"), ("reset-moe", "none"), ("reset-moe", "bin-ridge")),
)
def test_standalone_export_executes_in_isolated_process(tmp_path, arm, refine):
  path = tmp_path / "actor.pt"
  export_actor(PolicyCore(arm, True, reset_refine=refine), path)
  isolated_export_check(path)


@pytest.mark.parametrize("full", (False, True))
@pytest.mark.parametrize("refine", ("none", "bin-ridge"))
@torch.no_grad()
def test_reset_moe_portable_clock_and_motor_parity(tmp_path, full, refine):
  torch.manual_seed(677)
  parent = PolicyCore("moe-t1", full).eval()
  core = PolicyCore("reset-moe", full, reset_refine=refine).eval()
  if refine == "bin-ridge":
    core.reset_estimator.ridge.normal_(std=0.3)
    core.reset_estimator.ridge[:, -1] = 3.25
  core.load_moe_controller(parent)
  assert not core.recurrent and not any(p.requires_grad for p in core.parameters())
  path = tmp_path / "actor.pt"
  export_actor(core, path)
  with zipfile.ZipFile(path) as archive:
    for entry in archive.namelist():
      if entry.endswith(".py"):
        code = archive.read(entry)
        assert b'"cpu"' not in code and b"'cpu'" not in code, entry

  history = torch.randn(16, 4, 93) * 0.1
  history[..., 64:] = 0  # Zero last actions do not imply an episode boundary.
  history[0] = 0
  history[0, :, 2] = -1
  resets = torch.zeros(16, 4, dtype=torch.bool)
  resets[0] = resets[11] = True
  resets[4, 2] = True
  resets[8, ::2] = True
  cpu = []
  for device_name in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
    device = torch.device(device_name)
    actor = torch.jit.load(str(path), map_location=device).eval()
    core.to(device)
    parent.to(device)
    # The evaluator compares the very first call to the optimized second one.
    probe = torch.zeros(2, 93, device=device)
    initial = actor.init_state(2, device)
    cold = actor.step(probe, initial)
    warm = actor.step(probe, initial)
    torch.testing.assert_close(cold, warm, rtol=0, atol=0)
    state = actor.init_state(4, device)
    assert set(state) == {"clip", "frame", "history", "seen"}
    assert state["clip"].dtype == state["frame"].dtype == torch.long
    eager = core.initial(history[0].to(device))
    oracle = parent.initial(history[0].to(device))
    for step, x in enumerate(history.to(device)):
      done = resets[step].to(device)
      before = core.reset_state(state, done)
      for key, value in before.items():
        assert not value[done].any()
        assert torch.equal(value[~done], state[key][~done])
      action, state = actor.step(x, before)
      eager = core.reset_state(eager, done)
      expected, _, _, eager, _ = core.step(x, eager, x[:, :0])
      torch.testing.assert_close(state, eager, rtol=0, atol=0)
      torch.testing.assert_close(action, expected, rtol=0, atol=0)
      clip, frame = state["clip"], state["frame"]
      assert torch.equal(clip[~done], before["clip"][~done])
      next_frame = (before["frame"] + 1).clamp_max(core.scope_frames - 1)
      assert torch.equal(frame[~done], next_frame[~done])
      if done.any():
        decoded = core.reset_estimator.decode(x[done])
        assert torch.equal(clip[done], decoded[0])
        assert torch.equal(frame[done], decoded[1])
      if step == 0:
        assert torch.equal(action, action[:1].expand_as(action))
      ref = torch.stack((clip, frame), 1)
      oracle = parent.reset_state(oracle, done)
      motor, _, _, oracle, _ = parent.step(x, oracle, ref)
      assert torch.equal(motor, expected)
      if device_name == "cpu":
        cpu.append((action, state))
      else:
        torch.testing.assert_close(action.cpu(), cpu[step][0], rtol=0, atol=1e-6)
        for key, value in state.items():
          assert torch.equal(value.cpu(), cpu[step][1][key])


@torch.no_grad()
def test_reset_moe_interventions_preserve_independent_predictions():
  core = PolicyCore("reset-moe", False)
  parent = PolicyCore("moe-t1", False)
  core.load_moe_controller(parent)
  x = torch.randn(9, 93)
  x[:] = x[0].clone()
  ref = torch.stack((torch.arange(9), torch.arange(9) * 50, torch.full((9,), 1499)), 1)
  initial = core.initial(x)
  blind, _, _, predicted, _ = core.step(x, initial, ref)
  altered, _, _, updated, _ = core.step(x, initial, ref.flip(0))
  assert torch.equal(blind, altered)
  torch.testing.assert_close(updated, predicted, rtol=0, atol=0)
  torch.testing.assert_close(blind, blind[:1].expand_as(blind), rtol=0, atol=1e-6)
  for intervention in ("true-id", "true-phase", "true-both"):
    actual, _, _, state, _ = core.step(x, initial, ref, intervention)
    torch.testing.assert_close(state, predicted, rtol=0, atol=0)
    coords = ref.clone()
    if intervention == "true-phase":
      coords[:, 0] = predicted["clip"]
    if intervention == "true-id":
      coords[:, 1] = predicted["frame"]
    expected, _, _, _, _ = parent.step(x, parent.initial(x), coords)
    assert torch.equal(actual, expected)


@torch.no_grad()
def test_bin_ridge_fit_legal_windows_and_raw_sensor_decode():
  estimator = ResetEstimator(1500, "bin-ridge")
  k = estimator.bins
  lengths = torch.tensor([87, 99] + [51] * 7)
  clean = torch.full((int(lengths.sum()), 58), torch.nan)
  clean[:37] = 0
  clean[:37, 0] = torch.arange(37) * 0.2 + 1
  clean[87:136] = 0
  clean[87:136, 29] = torch.arange(49) * -0.1
  table = fit_bin_ridge(clean, lengths, k, 16)
  assert table.shape == (9 * k, 59) and table.dtype == torch.float32
  assert table.isfinite().all()
  assert not table[::k].any() and not table[4:k].any()
  assert not table[2 * k :].any()
  # Center 48 in clip zero has just one legal support frame (36).
  assert table[3, 58] == -12 and not table[3, :58].any()
  variance = torch.arange(-12, 13).float().square().mean()
  for row, col, slope, noise in ((1, 0, 0.2, 0.0102), (k + 1, 29, -0.1, 0.0100)):
    expected = slope * variance / (variance * slope**2 + noise / 3)
    torch.testing.assert_close(table[row, col], expected)
  estimator.ridge.copy_(table)
  estimator.mean.fill_(5)
  estimator.scale.fill_(3)
  layer = estimator.net[-1]
  assert isinstance(layer, torch.nn.Linear) and layer.bias is not None
  layer.weight.zero_()
  for c, start in enumerate((0, 87)):
    layer.bias.fill_(-100)
    layer.bias[c * k + 1] = 0
    raw = torch.zeros(25, 93)
    raw[:, 6:35] = clean[start + 4 : start + 29, :29]
    raw[:, 35:64] = clean[start + 4 : start + 29, 29:] / 4
    clip, frame = estimator.decode(raw)
    assert (clip == c).all() and torch.equal(frame, torch.arange(4, 29))
    raw[:, 6:64] *= 1000
    assert (estimator.decode(raw)[1] == 28).all()


@torch.no_grad()
def test_legacy_reset_state_and_first_bin_are_unchanged():
  legacy = BlindActor(BlindOptions("reset-moe"))
  saved = legacy.state_dict()
  assert not any("ridge" in key for key in saved)
  BlindActor(BlindOptions("reset-moe", reset_refine="none")).load_state_dict(saved)
  original = legacy.core.reset_estimator
  layer = original.net[-1]
  assert isinstance(layer, torch.nn.Linear) and layer.bias is not None
  layer.weight.zero_()
  layer.bias.fill_(-100)
  layer.bias[original.bins : original.bins + 2] = torch.tensor([1.0, 0.0])
  refined = ResetEstimator(1500, "bin-ridge")
  refined.net.load_state_dict(original.net.state_dict())
  refined.ridge.fill_(10)
  raw = torch.randn(4, 93)
  expected = original._scores(raw)
  assert expected[1].tolist() == [4] * 4
  torch.testing.assert_close(refined._scores(raw), expected, rtol=0, atol=0)


@pytest.mark.parametrize("refine", ("none", "bin-ridge"))
@torch.no_grad()
def test_reset_decoder_masks_clip_boundaries_and_clamps_scope(refine):
  estimator = ResetEstimator(1500, refine)
  layer = estimator.net[-1]
  assert isinstance(layer, torch.nn.Linear) and layer.bias is not None
  layer.weight.zero_()
  layer.bias.fill_(-100)
  k = estimator.bins
  # A high score at the previous clip's last anchor must not affect this mean.
  layer.bias[k - 1 : k + 2] = torch.tensor([0.9, 1.0, 0.0])
  clip, frame = estimator.decode(torch.zeros(1, 93))
  assert (clip.item(), frame.item()) == (1, 4)
  layer.bias[-1] = 2
  clip, frame = estimator.decode(torch.zeros(1, 93))
  assert (clip.item(), frame.item()) == (8, 1499)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA TorchScript fusion")
@pytest.mark.parametrize("refine", ("none", "bin-ridge"))
@torch.no_grad()
def test_reset_moe_cuda_preserves_half_frame_rounding(tmp_path, refine):
  core = PolicyCore("reset-moe", True, reset_refine=refine)
  if refine == "bin-ridge":
    core.reset_estimator.ridge[265, 58] = 2.5
  layer = core.reset_estimator.net[-1]
  assert isinstance(layer, torch.nn.Linear) and layer.bias is not None
  layer.weight.zero_()
  layer.bias.fill_(-100)
  # Anchors 4240 and 4256 with mass 27/32 and 5/32 yield 4242.5 exactly.
  layer.bias[265:267] = torch.tensor([27.0, 5.0]).log()
  path = tmp_path / "actor.pt"
  export_actor(core, path)
  actor = torch.jit.load(str(path), map_location="cuda:0")
  x = torch.zeros(2, 93, device="cuda:0")
  state = actor.init_state(len(x), x.device)
  for _ in range(3):
    _, fresh = actor.step(x, state)
    assert fresh["frame"].tolist() == [4242, 4242]


def test_clip_direction_uses_recording_basename():
  assert clip_direction("lch_fixed_v5/nishizhen_001_zhenghuibo") == "nishizhen"
  assert clip_direction("lch_fixed_v5/shunshizhen_001_zhangchenming") == "shunshizhen"


def test_motion_validation_checks_ordered_npz_hashes():
  clips = [{"sha256": str(i)} for i in range(9)]
  source = {"sha256": "same-yaml", "clips": clips}
  validate_motions(source, source)
  for i in range(9):
    changed = clips.copy()
    changed[i] = {"sha256": "other"}
    with pytest.raises(ValueError, match="motion data"):
      validate_motions(source, {**source, "clips": changed})


def test_privileged_comparator_cannot_use_blind_abi(tmp_path):
  with pytest.raises(ValueError, match="oracle inputs"):
    export_actor(PolicyCore("t0", False), tmp_path / "actor.pt")


@pytest.mark.parametrize("graft", ("dual", "fifo", "selective", "odom"))
@torch.no_grad()
def test_staged_graft_initial_actions_match_parent(graft):
  parent = PolicyCore("staged", False).eval()
  grafted = PolicyCore("staged", False, graft=graft).eval()
  grafted.load_state_dict(parent.state_dict(), strict=False)
  x = torch.randn(3, 93)
  x[:, 2] = -1
  parent_state, graft_state = parent.initial(x), grafted.initial(x)
  for _ in range(12):
    action, _, _, parent_state, _ = parent.step(x, parent_state, x[:, :0])
    actual, _, _, graft_state, _ = grafted.step(x, graft_state, x[:, :0])
    assert torch.equal(actual, action)


def test_eval_draws_are_keyed_to_trial_not_execution_order():
  keys = torch.tensor([draw_key(42, clip, "frame-zero-noisy", 0) for clip in range(9)])
  shuffled = torch.tensor([2, 4, 5, 8, 0])
  same = counter_uniform(keys, 123, 500, 64)
  assert torch.equal(same[shuffled], counter_uniform(keys[shuffled], 123, 500, 64))
  assert not torch.equal(same, counter_uniform(keys, 124, 500, 64))
  assert not torch.equal(same, counter_uniform(keys, 123, 600, 64))
  draws = make_draws("dev", [1500] * 9, quick=False)
  rsi = [trial for trial in draws["trials"] if trial["condition"] == "RSI Clean"]
  push = [trial for trial in draws["trials"] if trial["condition"] == "RSI 2s Push"]
  assert len(rsi) == 256 * 9
  assert [trial["start"] for trial in rsi] == [trial["start"] for trial in push]
  fresh = make_draws("fresh", [1500] * 9, quick=False)
  assert fresh["seed"] != draws["seed"]
  assert fresh["trials"] != draws["trials"]


@pytest.mark.parametrize("full", (False, True))
@torch.no_grad()
def test_reset_residual_parent_confidence_and_portable_export(tmp_path, full):
  configure_torch_backends(allow_tf32=False)
  torch.manual_seed(345)
  parent = PolicyCore("reset-moe", full).eval()
  core = PolicyCore("reset-residual", full).eval()
  core.load_reset_parent(parent)
  assert all(
    name.startswith(("gru.", "input_encoder.", "residual_head.")) == param.requires_grad
    for name, param in core.named_parameters()
  )
  history = torch.randn(16, 5, 93) * 0.1
  history[..., 2] -= 1
  resets = torch.zeros(16, 5, dtype=torch.bool)
  resets[0] = resets[12] = True
  resets[2, 1] = True
  resets[7, ::2] = True
  x0 = history[0]
  initial = core.initial(x0)
  expected = parent.step(x0, parent.initial(x0), x0[:, :0])[0]
  assert torch.equal(core.step(x0, initial, x0[:, :0])[0], expected)
  core.residual_head[2].get_parameter("weight").normal_(std=0.025)
  core.residual_scale.uniform_(0.05, 2.0)
  path = tmp_path / "actor.pt"
  export_actor(core, path)
  with zipfile.ZipFile(path) as archive:
    for name in archive.namelist():
      if name.endswith(".py"):
        code = archive.read(name)
        assert b'"cpu"' not in code and b"'cpu'" not in code
  cpu = []
  for backend in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
    device = torch.device(backend)
    deploy = torch.jit.load(str(path), map_location=device).eval()
    core.to(device)
    parent.to(device)
    live = core.initial(x0.to(device))
    base = parent.initial(x0.to(device))
    state = deploy.init_state(5, device)
    assert set(state) == {*base, "h", "reset_conf", "reset_margin"}
    for i, raw in enumerate(history.to(device)):
      done = resets[i].to(device)
      before = core.reset_state(live, done)
      assert not before["h"][done].any()
      action, _, _, live, _ = core.step(raw, before, raw[:, :0])
      zero = core.step(raw, before, raw[:, :0], "zero-residual")[0]
      original, _, _, base, _ = parent.step(
        raw, parent.reset_state(base, done), raw[:, :0]
      )
      assert torch.equal(zero, original)
      assert (action - zero).abs().le(core.residual_scale + 1e-6).all()
      assert not torch.equal(action, zero)
      for key in ("reset_conf", "reset_margin"):
        assert torch.equal(live[key][~done], before[key][~done])
      torch.testing.assert_close(
        live["reset_conf"][:, :1], (live["reset_margin"] / 5).tanh()
      )
      emitted, state = deploy.step(raw, core.reset_state(state, done))
      torch.testing.assert_close(emitted, action, rtol=0, atol=0)
      torch.testing.assert_close(state, live, rtol=0, atol=0)
      if backend == "cpu":
        cpu.append(emitted)
      else:
        torch.testing.assert_close(emitted.cpu(), cpu[i], rtol=0, atol=1e-6)


@torch.no_grad()
def test_confidence_is_computed_only_on_reset_rows():
  core = PolicyCore("reset-residual", False)
  calls = []
  core.reset_estimator.net.register_forward_hook(
    lambda _module, inputs, _output: calls.append(len(inputs[0]))
  )
  x = torch.randn(4, 93)
  state = core.initial(x)
  for i in range(12):
    if i == 5:
      state = core.reset_state(state, torch.tensor([False, True, False, False]))
    _, _, _, state, _ = core.step(x, state, x[:, :0])
  assert calls == [4, 1]
