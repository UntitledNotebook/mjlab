"""PULSE teachers import only the ScaleTrack actor's mean-action weights."""

from pathlib import Path

import pytest
import torch
from tensordict import TensorDict

from mjlab.tasks.pulse.teacher import load_teacher
from mjlab.tasks.scaletrack.policy import ScaleTrackModel
from mjlab.tasks.scaletrack.rl import TransformerCfg


@pytest.mark.parametrize("legacy", [False, True])
def test_teacher_loads_actor_only(tmp_path: Path, legacy: bool) -> None:
  obs = TensorDict(
    {
      "actor": torch.randn(2, 3, 64),
      "action": torch.randn(2, 3, 29),
      "actor_task": torch.randn(2, 6, 267),
    },
    batch_size=[2],
  )
  cfg = TransformerCfg(embedding_dim=16, num_heads=2, ff_dim=16, num_layers=1)
  source_actor = ScaleTrackModel(
    obs,
    {"actor": ["actor", "action", "actor_task"]},
    "actor",
    29,
    embedding_dim=cfg.embedding_dim,
    num_heads=cfg.num_heads,
    ff_dim=cfg.ff_dim,
    num_layers=cfg.num_layers,
    init_std=0.8,
  ).eval()
  state = source_actor.state_dict()
  state["mlp.projection_head.weight"].normal_()
  missing_key = "mlp.projection_head.weight"
  checkpoint_key = "actor_state_dict"
  if legacy:
    checkpoint_key = "model_state_dict"
    std = state.pop("distribution.std_param")
    state = {"actor." + key.removeprefix("mlp."): v for key, v in state.items()}
    for suffix in ("weight", "bias"):
      state[f"actor_task_embedder.task_projection.{suffix}"] = state.pop(
        f"actor.task_projection.{suffix}"
      )
    state["std"] = std
    missing_key = "actor.projection_head.weight"

  path = tmp_path / "teacher.pt"
  torch.save({checkpoint_key: state}, path)
  teacher = load_teacher(path, obs, 29, cfg, "cpu")
  assert not teacher.training
  assert teacher.distribution is None
  assert all(not param.requires_grad for param in teacher.parameters())
  with torch.inference_mode():
    torch.testing.assert_close(teacher(obs), source_actor(obs))

  state.pop(missing_key)
  torch.save({checkpoint_key: state}, path)
  with pytest.raises(RuntimeError, match=r"Missing key.*mlp\.projection_head\.weight"):
    load_teacher(path, obs, 29, cfg, "cpu")
