"""Checkpoint loading for the frozen ScaleTrack action teacher."""

from pathlib import Path

import torch
from tensordict import TensorDict

from mjlab.tasks.scaletrack.policy import ScaleTrackModel
from mjlab.tasks.scaletrack.rl import TransformerCfg, import_scalebfm_network

from .model import OBS_GROUPS


def load_teacher(
  checkpoint_path: Path,
  obs: TensorDict,
  num_actions: int,
  cfg: TransformerCfg,
  device: str | torch.device,
  *,
  short_attention: bool = True,
) -> ScaleTrackModel:
  """Load a native ScaleTrack or legacy ScaleBFM actor for mean-action inference."""
  checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
  if "model_state_dict" in checkpoint:
    state = import_scalebfm_network(checkpoint["model_state_dict"], "actor")
  else:
    state = checkpoint["actor_state_dict"]
    state.pop("distribution.std_param", None)

  teacher = ScaleTrackModel(
    obs,
    {"actor": list(OBS_GROUPS)},
    "actor",
    num_actions,
    embedding_dim=cfg.embedding_dim,
    num_heads=cfg.num_heads,
    ff_dim=cfg.ff_dim,
    num_layers=cfg.num_layers,
    short_attention=short_attention,
  )
  teacher.load_state_dict(state)
  return teacher.to(device).eval().requires_grad_(False)
