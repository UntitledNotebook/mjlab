"""PULSE motion encoder and proprioceptive motor model for ScaleTrack."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
from rsl_rl.modules import MLP
from tensordict import TensorDict
from torch import Tensor, nn

from mjlab.tasks.scaletrack.policy import HumanoidTransformer

OBS_GROUPS = ("actor", "action", "actor_task")


@dataclass
class PulseModelCfg:
  latent_dim: int = 32
  embedding_dim: int = 384
  num_heads: int = 6
  ff_dim: int = 384
  num_layers: int = 6
  prior_hidden_dims: tuple[int, ...] = (1536, 1024, 512)
  decoder_hidden_dims: tuple[int, ...] = (3096, 2048, 1024)
  short_attention: bool = True
  """Use short-sequence attention for the posterior and frozen teacher."""


def _gaussian_parameters(output: Tensor) -> tuple[Tensor, Tensor]:
  mean, log_variance = output.chunk(2, dim=-1)
  # Bound the variance ratio and inverse variance used in the Gaussian KL.
  return mean, log_variance.clamp(-5.0, 5.0)


def sample_latent(mean: Tensor, log_variance: Tensor) -> Tensor:
  """Sample a diagonal Gaussian with gradients through its parameters."""
  return mean + torch.randn_like(mean) * (0.5 * log_variance).exp()


class PulseMotor(nn.Module):
  """Learn a latent prior and decode latents into joint actions."""

  def __init__(self, prop_shape: tuple[int, int], num_actions: int, cfg: PulseModelCfg):
    super().__init__()
    self.prop_shape = prop_shape
    self.num_actions = num_actions
    prop_dim = math.prod(prop_shape)
    self.prior_net = MLP(
      prop_dim, 2 * cfg.latent_dim, cfg.prior_hidden_dims, activation="swish"
    )
    self.decoder = MLP(
      prop_dim + cfg.latent_dim,
      num_actions,
      cfg.decoder_hidden_dims,
      activation="swish",
    )

  def prior(self, proprioception: Tensor) -> tuple[Tensor, Tensor]:
    """Return the mean and log variance given proprioceptive history."""
    return _gaussian_parameters(self.prior_net(proprioception.flatten(-2)))

  def decode(self, proprioception: Tensor, latent: Tensor) -> Tensor:
    """Decode a latent using the current proprioceptive history."""
    return self.decoder(torch.cat((proprioception.flatten(-2), latent), dim=-1))

  def forward(self, proprioception: Tensor, latent_residual: Tensor) -> Tensor:
    """Decode a downstream policy's residual around the learned prior mean."""
    prior_mean, _ = self.prior(proprioception)
    return self.decode(proprioception, prior_mean + latent_residual)


def load_motor(path: Path, device: str | torch.device = "cpu") -> PulseMotor:
  """Load the distilled prior and decoder for downstream control."""
  checkpoint = torch.load(path, map_location=device, weights_only=True)
  motor = PulseMotor(
    checkpoint["prop_shape"],
    checkpoint["num_actions"],
    PulseModelCfg(**checkpoint["model_cfg"]),
  ).to(device)
  motor.load_state_dict(checkpoint["motor_state_dict"])
  return motor.eval().requires_grad_(False)


class PulseModel(nn.Module):
  """Encode ScaleTrack actor observations and decode actions from the latent."""

  def __init__(self, obs: TensorDict, num_actions: int, cfg: PulseModelCfg):
    super().__init__()
    self.cfg = cfg
    prop, action, task = (obs[key] for key in OBS_GROUPS)
    prop_shape = (prop.shape[1], prop.shape[2])
    self.encoder = HumanoidTransformer(
      prop_shape,
      (action.shape[1], action.shape[2]),
      (task.shape[1], task.shape[2]),
      2 * cfg.latent_dim,
      cfg.embedding_dim,
      cfg.num_heads,
      cfg.ff_dim,
      cfg.num_layers,
      mask_targets=True,
      short_attention=cfg.short_attention,
    )
    self.motor = PulseMotor(prop_shape, num_actions, cfg)

  def posterior(self, obs: TensorDict) -> tuple[Tensor, Tensor]:
    """Return the mean and log variance given ScaleTrack actor observations."""
    return self.encode(*(cast(Tensor, obs[key]) for key in OBS_GROUPS))

  def encode(
    self, proprioception: Tensor, action_history: Tensor, actor_task: Tensor
  ) -> tuple[Tensor, Tensor]:
    return _gaussian_parameters(
      self.encoder.encode(proprioception, action_history, actor_task)
    )

  def act(self, obs: TensorDict, *, sample: bool = True) -> Tensor:
    """Imitate the reference motion using a posterior sample or its mean."""
    mean, log_variance = self.posterior(obs)
    latent = sample_latent(mean, log_variance) if sample else mean
    return self.motor.decode(cast(Tensor, obs["actor"]), latent)
