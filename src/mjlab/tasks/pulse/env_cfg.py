"""ScaleTrack simulation and actor observations for PULSE distillation."""

from typing import cast

import torch
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.types import VecEnvObs
from mjlab.tasks.scaletrack.env_cfg import scaletrack_env_cfg

from .model import OBS_GROUPS


def pulse_env_cfg() -> ManagerBasedRlEnvCfg:
  cfg = scaletrack_env_cfg()
  cfg.observations = {key: cfg.observations[key] for key in OBS_GROUPS}
  cfg.rewards = {}
  return cfg


def pulse_observations(obs: VecEnvObs, num_envs: int) -> TensorDict:
  return TensorDict(
    {key: cast(torch.Tensor, obs[key]) for key in OBS_GROUPS}, batch_size=(num_envs,)
  )
