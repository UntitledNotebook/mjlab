"""Standalone inference and evaluation pairing checks."""

import zipfile

import pytest
import torch
from tensordict import TensorDict

from mjlab.tasks.blind_tracking.evaluation import (
  counter_uniform,
  draw_key,
  isolated_export_check,
  make_draws,
)
from mjlab.tasks.blind_tracking.policy import ARMS, ORACLES, PolicyCore, export_actor
from mjlab.tasks.blind_tracking.rl import BlindActor, BlindOptions, observation


@pytest.mark.parametrize(
  ("arm", "graft"),
  [(arm, None) for arm in ARMS if arm not in ORACLES]
  + [("staged", graft) for graft in ("dual", "fifo", "selective", "odom")],
)
@torch.no_grad()
def test_cpu_export_matches_eager_on_cpu_and_cuda(arm, graft, tmp_path):
  torch.manual_seed(68)
  core = PolicyCore(arm, True, graft=graft).eval()
  if graft is not None:
    # Exercise the graft's readout in the action path.
    core.graft_projection.weight.normal_(std=0.01)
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
    for step, sensors in enumerate(history.to(device)):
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
  new_constants = {"chunk_min_ages", "bank_indices", "recent_slots"}
  buffer_names = {name.rsplit(".", 1)[-1] for name, _ in core.named_buffers()}
  expected = {"chunk_min_ages"}
  if mode != "dual":
    expected.add("bank_indices")
  if mode in ("selective", "odom"):
    expected.add("recent_slots")
  assert buffer_names & new_constants == expected
  checkpoint = core.state_dict()
  assert not new_constants.intersection(name.rsplit(".", 1)[-1] for name in checkpoint)
  PolicyCore(f"mem-{mode}", True).load_state_dict(checkpoint, strict=True)


@pytest.mark.parametrize("arm", ("blind", "hybrid", "detached", "staged", "mem-odom"))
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


def test_standalone_export_executes_in_isolated_process(tmp_path):
  path = tmp_path / "actor.pt"
  export_actor(PolicyCore("mem-odom", True), path)
  isolated_export_check(path)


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
