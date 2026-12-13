"""RSL-RL 5.4.2 PPO with frozen rollout statistics and causal actor replay."""

import hashlib
import math
import statistics
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from typing import Any, NamedTuple, cast

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.models import MLPModel
from rsl_rl.modules import GaussianDistribution
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict
from torch import nn
from torch.distributed import distributed_c10d as dist
from torch.nn import functional as F
from torch.nn.utils.rnn import PackedSequence

from mjlab.rl import MjlabOnPolicyRunner, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends

from .bayes import BayesEmission
from .mdp import motion
from .memory import MemoryState
from .odometry import odometry_loss, planar_target
from .policy import (
  DETACHED,
  STAGED_STATE_KEYS,
  STAGED_WARMUP_STEPS,
  FrozenRolloutNormalizer,
  PolicyCore,
  export_actor,
  mlp,
)
from .targets import FUTURE_ARMS, AuxiliaryHeads, ReferenceTargets, SlowTargets


class ReplayFeatures(NamedTuple):
  main_h: torch.Tensor
  slow_m: torch.Tensor | None


def observation(obs: TensorDict, key: str | tuple[str, ...]) -> torch.Tensor:
  return cast(torch.Tensor, obs[key])


def independent_seed(seed: int, rank: int, purpose: str) -> int:
  digest = hashlib.blake2b(f"{seed}:{rank}:{purpose}".encode(), digest_size=8)
  return int.from_bytes(digest.digest(), "little") % (2**32 - 1)


@dataclass
class BlindOptions:
  arm: str = "blind"
  full: bool = False
  include_nav: bool = False
  aux_weight: float = 0.1
  aux_grad_cap: bool = False
  detach_explicit: bool = False
  graft: str | None = None
  staged_trunk_lr_scale: float = 0.1
  hierarchy_nonlinear: bool = True
  actor_lr: float | None = None
  actor_lr_max: float | None = None
  critic_lr: float | None = None
  ppo_kl_limit: float | None = None
  freeze_actor_normalizer: bool = False
  blind_dagger: bool = False
  blind_aux: bool = False
  t0_preview: str = "none"
  actor_lr_end: float | None = None
  memory_coverage_slots: int = 0
  pose_tag_dim: int = 20
  freeze_odometer: bool = False
  reset_refine: str = "none"
  moe_stage: str | None = None
  moe_updates: int = 0
  entropy_coef: float | None = None
  init_action_std: float | None = None
  action_std_min: float | None = None
  action_std_max: float | None = None
  anchor_grad_target: float = 0.20
  anchor_grad_cap: float = 0.30
  anchor_decay_frac: float = 0.80

  def __post_init__(self) -> None:
    if self.moe_stage is None:
      return
    self.freeze_actor_normalizer = True
    self.aux_weight = 0.0
    self.critic_lr = self.critic_lr or 3e-4
    if self.moe_stage == "warm":
      self.init_action_std = self.init_action_std or 0.15
      self.ppo_kl_limit = None
    else:
      self.actor_lr = self.actor_lr or 3e-6
      self.actor_lr_max = self.actor_lr_max or self.actor_lr
      self.actor_lr_end = self.actor_lr_end or 1e-6
      self.ppo_kl_limit = self.ppo_kl_limit or 0.020
      self.action_std_min = self.action_std_min or 0.12
      self.action_std_max = self.action_std_max or 0.30

  def validate_preview(self, checkpoint: dict) -> None:
    if checkpoint.get("t0_preview", "none") != self.t0_preview:
      raise ValueError("T0 preview horizons differ between checkpoint and manifest")

  def match_checkpoint_hierarchy(self, checkpoint: dict) -> None:
    key = "core.memory.layers.0.pose_keys.weight"
    if key in checkpoint["actor_state_dict"]:
      self.pose_tag_dim = checkpoint["actor_state_dict"][key].shape[1]
    if self.arm == "staged":
      self.hierarchy_nonlinear = (
        "core.hierarchy.clip_proj.weight" in checkpoint["actor_state_dict"]
      )
    elif self.arm == "hier-time":
      self.hierarchy_nonlinear = (
        "hierarchy.clip_proj.weight" in checkpoint["aux_state_dict"]
      )


@dataclass
class BlindRunnerCfg(RslRlOnPolicyRunnerCfg):
  blind: BlindOptions = field(default_factory=BlindOptions)


def make_runner_cfg(options: BlindOptions) -> BlindRunnerCfg:
  return BlindRunnerCfg(
    experiment_name="blind_tracking",
    logger="tensorboard",
    upload_model=False,
    num_steps_per_env=192 if options.full else (48 if options.arm == "staged" else 24),
    max_iterations=625 if options.full else 2500,
    save_interval=125 if options.full else 500,
    blind=options,
    algorithm=RslRlPpoAlgorithmCfg(
      class_name="mjlab.tasks.blind_tracking.rl:BlindAuxPPO",
      entropy_coef=0.005 if options.entropy_coef is None else options.entropy_coef,
      use_clipped_value_loss=options.moe_stage != "warm",
    ),
  )


class BlindActor(nn.Module):
  def __init__(self, options: BlindOptions):
    super().__init__()
    self.core = PolicyCore(
      options.arm,
      options.full,
      include_nav=options.include_nav,
      detach_explicit=options.detach_explicit,
      graft=options.graft,
      hierarchy_nonlinear=options.hierarchy_nonlinear,
      t0_preview=options.t0_preview,
      memory_coverage_slots=options.memory_coverage_slots,
      pose_tag_dim=options.pose_tag_dim,
      reset_refine=options.reset_refine,
    )
    if options.freeze_odometer:
      self.core.memory.odometer.requires_grad_(False)
    self.distribution = GaussianDistribution(29)
    self.state: MemoryState = {}

  def forward(self, obs: TensorDict) -> torch.Tensor:
    x = observation(obs, "actor")
    if not self.state:
      self.state = self.core.initial(x)
    action, _, _, self.state, _ = self.core.step(x, self.state, self.reference(obs))
    return action

  def reset(self, dones: torch.Tensor | None = None) -> None:
    self.state = {} if dones is None else self.core.reset_state(self.state, dones)

  def reference(self, obs: TensorDict) -> torch.Tensor:
    if self.core.arm == "t0":
      return observation(obs, "geometry")
    return cast(torch.Tensor, obs.get("reference", observation(obs, "actor")[..., :0]))

  @property
  def output_std(self):
    return self.distribution.std


class BlindCritic(nn.Module):
  def __init__(self, width: int):
    super().__init__()
    self.normalizer = FrozenRolloutNormalizer(width)
    self.net = mlp(width, 1)

  def forward(self, obs: TensorDict) -> torch.Tensor:
    return self.net(self.normalizer(obs["critic"]))

  def get_hidden_state(self) -> None:
    return None

  def reset(self, hidden_state=None) -> None:
    del hidden_state


def padded_gru(
  gru: nn.GRU, x: torch.Tensor, dones: torch.Tensor, first: torch.Tensor
) -> torch.Tensor:
  """Run reset-delimited trajectories in one packed GRU call and restore order."""
  steps, batch = x.shape[:2]
  ended = F.pad(dones[:-1, :, 0].bool(), (0, 0, 0, 1), value=True)
  ends = ended.T.flatten().nonzero().flatten() + 1
  starts = F.pad(ends[:-1], (1, 0))
  lengths, order = (ends - starts).sort(descending=True)
  starts = starts[order]
  step = torch.arange(steps, device=x.device)[:, None]
  valid = step < lengths
  indices = (starts + step)[valid]
  sizes = valid.sum(1).cpu()
  sizes = sizes[sizes > 0]
  trajectories = PackedSequence(x.transpose(0, 1).flatten(0, 1)[indices], sizes)
  hidden = torch.where((starts % steps == 0)[:, None], first[starts // steps], 0.0)
  output, _ = gru(trajectories, hidden.unsqueeze(0))
  packed = output.data
  restored = packed.new_empty((batch * steps, packed.shape[-1]))
  return restored.index_copy_(0, indices, packed).view(batch, steps, -1).transpose(0, 1)


def rectangular_history(
  raw: torch.Tensor,
  dones: torch.Tensor,
  state: MemoryState,
) -> torch.Tensor:
  frames = torch.cat((state["history"].transpose(0, 1), raw), dim=0)
  previous = frames[1:-1]
  second = frames[:-2]
  reset = torch.cat((~state["seen"][None], dones[:-1, :, 0].bool()), dim=0)
  previous = torch.where(reset[..., None], raw, previous)
  old_reset = F.pad(reset[:-1], (0, 0, 1, 0), value=False)
  second = torch.where(old_reset[..., None], previous, second)
  second = torch.where(reset[..., None], raw, second)
  return torch.stack((second, previous, raw), dim=-2)


def rank_mean(x: torch.Tensor) -> torch.Tensor:
  if dist.is_initialized():
    dist.all_reduce(x)
    x /= dist.get_world_size()
  return x


@torch.no_grad()
def population_moments(x: torch.Tensor):
  """Reduce rows globally before forming per-column population variances."""
  rows = x.reshape(-1, x.shape[-1]).double()
  totals = torch.cat((rows.sum(0), rows.square().sum(0), rows.new_tensor([len(rows)])))
  if dist.is_initialized():
    dist.all_reduce(totals)
  count = totals[-1]
  mean, second = (totals[:-1] / count).chunk(2)
  return count, mean, second, (second - mean.square()).clamp_min(0)


def gradients(loss: torch.Tensor, parameters: list[nn.Parameter]) -> torch.Tensor:
  derivatives = torch.autograd.grad(
    loss, parameters, retain_graph=True, allow_unused=True
  )
  return rank_mean(
    torch.cat(
      [
        (torch.zeros_like(param) if grad is None else grad).flatten()
        for param, grad in zip(parameters, derivatives, strict=True)
      ]
    )
  )


def zero_participation(parameters: list[nn.Parameter]) -> torch.Tensor:
  return 0.0 * torch.stack([param.sum() for param in parameters]).sum()


class BlindAuxPPO(PPO):
  """Use RSL storage and return computation; own the recurrent replay contract."""

  @staticmethod
  def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str):
    configure_torch_backends(allow_tf32=False)
    env = cast(RslRlVecEnvWrapper, env)
    options = BlindOptions(**cfg["blind"])
    settings = dict(cfg["algorithm"])
    settings.pop("class_name")
    settings.pop("share_cnn_encoders")
    cfg["algorithm"]["rnd_cfg"] = None
    return BlindAuxPPO(
      obs,
      env,
      options,
      cfg["num_steps_per_env"],
      device=device,
      multi_gpu_cfg=cfg["multi_gpu"],
      **settings,
    )

  def __init__(
    self,
    obs: TensorDict,
    env: RslRlVecEnvWrapper,
    options: BlindOptions,
    steps: int,
    *,
    device: str,
    **settings: Any,
  ):
    actor = BlindActor(options).to(device)
    critic = BlindCritic(obs["critic"].shape[-1]).to(device)
    replay_inputs = obs.exclude("aux_targets")
    self.exclude_geometry = options.blind_dagger or options.moe_stage == "anchor"
    if self.exclude_geometry:
      # T0 consumes geometry live. Only its mean labels enter student replay.
      replay_inputs = replay_inputs.exclude("geometry")
    storage = RolloutStorage(
      "rl", env.num_envs, steps, replay_inputs, [env.num_actions], device
    )
    self.data = cast(TensorDict, storage.observations)
    storage.actions_log_prob = storage.actions_log_prob.double()
    if "aux_targets" in obs:
      targets = cast(TensorDict, obs["aux_targets"])
      self.data["aux_targets"] = TensorDict(
        {
          key: cast(torch.Tensor, value).new_zeros((steps, *value.shape))
          for key, value in targets.items()
        },
        batch_size=(steps, env.num_envs),
      )
    super().__init__(
      cast(MLPModel, actor), cast(MLPModel, critic), storage, device=device, **settings
    )
    self.blind_actor = actor
    self.blind_critic = critic
    self.core = actor.core
    self.options = options
    self.env = env
    if "aux_targets" in obs and env.num_envs % self.num_mini_batches:
      raise ValueError("Per-rank environment count must be divisible by minibatches")
    width = 40 if options.include_nav else 36
    arm = options.arm
    has_memory = self.core.memory_mode is not None
    self.aux = AuxiliaryHeads(
      arm,
      self.core.seconds,
      width,
      has_memory,
      hierarchy_nonlinear=options.hierarchy_nonlinear,
      blind_aux=options.blind_aux,
    ).to(device)
    self.ref_targets = None
    if arm == "future-pose":
      self.ref_targets = ReferenceTargets(motion(env.unwrapped), 12, (5, 15))
    elif self.aux.arm in FUTURE_ARMS:
      self.ref_targets = ReferenceTargets(
        motion(env.unwrapped), width, (1, 2, 4, 8, 16)
      )
    self.slow_targets = (
      SlowTargets(motion(env.unwrapped), width) if has_memory else None
    )

    self.estimator_parameters: list[nn.Parameter] = []
    self.odom_parameters: list[nn.Parameter] = []
    if arm in DETACHED:
      self.estimator_parameters = list(
        chain(
          self.core.gru.parameters(),
          self.core.estimate_physical.parameters(),
          self.core.estimate_future.parameters(),
        )
      )
    if self.core.memory_mode == "odom" and not options.freeze_odometer:
      self.odom_parameters = list(self.core.memory.odometer.parameters())
    separate = {id(param) for param in self.estimator_parameters + self.odom_parameters}
    self.actor_parameters = [
      p
      for p in chain(actor.parameters(), self.aux.parameters())
      if id(p) not in separate and p.requires_grad
    ]
    self.value_parameters = list(critic.parameters())
    self.ppo_kl_limit = None if options.blind_dagger else options.ppo_kl_limit
    default_lr = self.learning_rate
    self.actor_lr_max = options.actor_lr_max or (
      3e-4 if self.ppo_kl_limit is not None else 1e-2
    )
    self.learning_rate = min(options.actor_lr or self.learning_rate, self.actor_lr_max)
    if options.blind_dagger:
      # CLI actor rates control polish. Imitation starts with its own schedule.
      self.learning_rate = (
        1e-4 if arm == "reset-residual" or options.graft else default_lr
      )
      default_lr = 3e-4
    # RSL's checkpoint API uses self.optimizer for the actor.
    self.actor_optimizer = torch.optim.Adam(
      self.actor_parameters, lr=self.learning_rate
    )
    self.optimizer = self.actor_optimizer
    if options.moe_stage == "warm":
      actor.requires_grad_(False)
      self.use_clipped_value_loss = False
    self.critic_optimizer = torch.optim.Adam(
      self.value_parameters, lr=options.critic_lr or default_lr
    )
    self.estimator_optimizer = (
      torch.optim.Adam(self.estimator_parameters, lr=1e-3)
      if self.estimator_parameters
      else None
    )
    self.odom_optimizer = (
      torch.optim.Adam(self.odom_parameters, lr=1e-3) if self.odom_parameters else None
    )
    if arm == "reset-residual" or options.graft:
      # Cache only outputs of the immutable controller. Recompute the entire
      # trainable branch, including recurrent state, on every replay.
      self.parent_actions = torch.empty_like(storage.actions)
    if arm == "reset-residual":
      self.reset_conf = storage.actions.new_empty(steps, env.num_envs, 3)
      self.reset_margin = storage.actions.new_empty(steps, env.num_envs)
    self.evictions = torch.full(
      (steps, env.num_envs), 255, device=device, dtype=torch.uint8
    )
    self.odom_poses = (
      torch.empty((steps, env.num_envs, 3), device=device)
      if self.core.memory_mode == "odom"
      else None
    )
    self.action_rng = torch.Generator(device=device)
    self.rollout_state: MemoryState = {}
    self.last_obs: TensorDict | None = None
    self.latent_teacher: BlindActor | None = None
    self.latent_labels = torch.empty(
      steps, env.num_envs, 256 if arm == "t0-latent" else 0, device=device
    )
    self.completed_updates = 0
    self.lr_decay: tuple[int, int, float, float] | None = None
    self.adapt_actor_normalizer = (
      arm != "reset-residual"
      and not options.graft
      and options.t0_preview == "none"
      and not options.freeze_actor_normalizer
      and self.ppo_kl_limit is None
    )
    self.staged_ppo_started = False
    self.rollback_count = 0
    self.zero_accept_streak = 0
    self.polish_updates = 0
    self.moe_start = 0
    self.warm_stage_meta: dict = {}
    self.std_bound_hits = 0
    self.anchor_teacher: BlindActor | None = None
    self.anchor_lambda0: float | None = None
    self.anchor_metrics: list[torch.Tensor] = []
    self.label_stats_source: str | None = None
    self.label_stats: dict = {}
    if options.moe_stage == "anchor":
      self.anchor_labels = torch.empty_like(storage.actions)
      self.mean_params = [
        p for p in self.actor_parameters if p is not actor.distribution.std_param
      ]
    self.last_grad_metrics: dict[str, float] = {}
    self.bayes = (
      BayesEmission(self.core.seconds).to(device) if arm == "staged" else None
    )
    self.bayes_optimizer = (
      torch.optim.Adam(self.bayes.parameters(), lr=1e-3) if self.bayes else None
    )
    self.action_rng.manual_seed(
      independent_seed(env.cfg.seed or 0, self.gpu_global_rank, "action")
    )

  @property
  def match_gru_steps(self) -> bool:
    # Packed cuDNN replay drifts from collection at polish's small action SD.
    return self.core.arm == "staged" or (
      self.options.blind_dagger
      and self.staged_ppo_started
      and self.core.arm in ("blind", "phys-future")
    )

  def act(
    self, obs: TensorDict, phase_offset: torch.Tensor | None = None
  ) -> torch.Tensor:
    # Simulator observations can alias tensors mutated in auto-reset.
    saved = (obs.exclude("geometry") if self.exclude_geometry else obs).clone()
    if self.anchor_active:
      assert self.anchor_teacher is not None
      with torch.no_grad():
        self.anchor_labels[self.storage.step].copy_(self.anchor_teacher(obs))
    if phase_offset is not None:
      frame = observation(saved, "reference")[:, 1]
      frame.add_(phase_offset).clamp_(0, self.core.scope_frames - 1)
    self.transition.observations = saved
    x = observation(saved, "actor")
    if not self.blind_actor.state:
      self.blind_actor.state = self.core.initial(x)
    if self.storage.step == 0:
      self.rollout_state = {
        name: value.clone() for name, value in self.blind_actor.state.items()
      }
    reference = self.blind_actor.reference(saved)
    live_state = self.blind_actor.state
    if self.match_gru_steps:
      # Use the same recurrent kernel width for collection and replay.
      steps = [
        self.core.step(
          x[rows],
          {name: value[rows] for name, value in live_state.items()},
          reference[rows],
        )
        for rows in self.blocks()
      ]
      mean = torch.cat([step[0] for step in steps])
      if self.core.graft:
        self.parent_actions[self.storage.step].copy_(
          torch.cat([step[1] for step in steps])
        )
      self.blind_actor.state = {
        name: torch.cat([step[3][name] for step in steps]) for name in live_state
      }
      slot = torch.cat([step[4] for step in steps])
    else:
      mean, base, _, self.blind_actor.state, slot = self.core.step(
        x, live_state, reference
      )
      if self.core.graft:
        self.parent_actions[self.storage.step].copy_(base)
      if self.core.arm == "reset-residual":
        step = self.storage.step
        self.parent_actions[step].copy_(base)
        self.reset_conf[step].copy_(self.blind_actor.state["reset_conf"])
        self.reset_margin[step].copy_(self.blind_actor.state["reset_margin"][:, 0])
    self.evictions[self.storage.step].copy_(slot)
    if self.odom_poses is not None:
      self.odom_poses[self.storage.step].copy_(self.blind_actor.state["odom_pose"])
    distribution = self.blind_actor.distribution
    distribution.update(mean)
    actions = mean + distribution.std * torch.randn(
      mean.shape, generator=self.action_rng, device=mean.device
    )
    self.transition.actions = actions
    self.transition.values = self.blind_critic(saved)
    self.transition.distribution_params = distribution.params
    self.transition.actions_log_prob = gaussian_log_prob(
      actions, mean, distribution.std
    )
    if self.latent_teacher is not None:
      teacher = self.latent_teacher
      if not teacher.state:
        teacher.state = teacher.core.initial(x)
      _, label, _, teacher.state, _ = teacher.core.step(
        x, teacher.state, observation(saved, "geometry")
      )
      self.latent_labels[self.storage.step].copy_(label)
    self.accumulate(saved)
    return actions

  def accumulate(self, obs: TensorDict) -> None:
    x = observation(obs, "actor")
    critic = observation(obs, "critic")
    if self.adapt_actor_normalizer:
      self.core.normalizer.accumulate(x)
    self.blind_critic.normalizer.accumulate(critic)
    if self.adapt_actor_normalizer and self.core.arm == "t0":
      self.core.geometry_normalizer.accumulate(observation(obs, "geometry"))
    if self.adapt_actor_normalizer and self.core.arm in DETACHED:
      self.core.estimator_normalizer.accumulate(x)
    if self.ppo_kl_limit is not None or self.options.moe_stage == "warm":
      return
    if "aux_targets" in obs:
      self.aux.physical_stats.accumulate(
        observation(obs, ("aux_targets", "physical"))[..., :43]
      )
    if self.core.arm == "dynamics":
      self.aux.dynamics_stats.accumulate(critic[..., 810:874])

  def commit(self) -> None:
    actor = self.blind_actor.modules() if self.adapt_actor_normalizer else ()
    aux = self.aux.modules() if self.ppo_kl_limit is None else ()
    for module in chain(actor, self.blind_critic.modules(), aux):
      if isinstance(module, FrozenRolloutNormalizer):
        module.commit()

  def process_env_step(
    self,
    obs: TensorDict,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    extras: dict,
  ) -> None:
    rewards = rewards.clone()
    if "time_outs" in extras:
      assert self.transition.values is not None
      rewards += self.gamma * self.transition.values.squeeze(-1) * extras["time_outs"]
    self.transition.rewards = rewards
    self.transition.dones = dones
    self.storage.add_transition(self.transition)
    self.transition.clear()
    self.blind_actor.reset(dones)
    if self.latent_teacher is not None:
      self.latent_teacher.reset(dones)
    if self.anchor_active:
      assert self.anchor_teacher is not None
      self.anchor_teacher.reset(dones)
    if self.storage.step == self.storage.num_transitions_per_env:
      self.last_obs = (
        obs.exclude("geometry") if self.exclude_geometry else obs
      ).clone()

  def blocks(self):
    width = self.storage.num_envs // self.num_mini_batches
    for start in range(0, self.storage.num_envs, width):
      yield slice(start, start + width)

  def replay(
    self,
    rows: slice,
    *,
    detach_residual: bool = False,
    live_evictions: bool = False,
  ):
    obs = cast(TensorDict, self.data[:, rows])
    state = {name: value[rows] for name, value in self.rollout_state.items()}
    return self.replay_block(
      obs,
      self.storage.dones[:, rows],
      state,
      None if live_evictions else self.evictions[:, rows],
      odom_poses=None if self.odom_poses is None else self.odom_poses[:, rows],
      detach_residual=detach_residual,
      graft_parent=self.parent_actions[:, rows] if self.core.graft else None,
      frozen_parent=(
        (self.parent_actions[:, rows], self.reset_conf[:, rows])
        if self.core.arm == "reset-residual"
        else None
      ),
    )

  def replay_block(
    self,
    obs: TensorDict,
    dones: torch.Tensor,
    state: MemoryState,
    evictions: torch.Tensor | None,
    *,
    odom_poses: torch.Tensor | None = None,
    detach_residual: bool = False,
    frozen_parent: tuple[torch.Tensor, torch.Tensor] | None = None,
    graft_parent: torch.Tensor | None = None,
  ):
    core = self.core
    raw = observation(obs, "actor")
    ref = self.blind_actor.reference(obs)
    normalized = core.normalizer(raw)
    prop = normalized
    if core.has_history and graft_parent is None:
      prop = core.normalizer(rectangular_history(raw, dones, state)).flatten(-2)
    h = raw[..., :0]
    if core.recurrent and (graft_parent is None or self.aux.arm == "phys-future"):
      gru_input = core.estimator_normalizer(raw) if core.arm in DETACHED else normalized
      if core.arm == "reset-residual":
        hidden = state["h"]
        outputs = []
        for step, sensor in enumerate(core.input_encoder(gru_input)):
          output = core.residual_cell(sensor, hidden)
          outputs.append(output)
          hidden = torch.where(dones[step].bool(), 0.0, output)
        h = torch.stack(outputs)
      elif self.match_gru_steps:
        hidden = state["h"].unsqueeze(0)
        outputs = []
        for step, sensor in enumerate(gru_input):
          output, hidden = core.gru(sensor.unsqueeze(0), hidden)
          outputs.append(output.squeeze(0))
          hidden = torch.where(dones[step].bool().unsqueeze(0), 0.0, hidden)
        h = torch.stack(outputs)
      else:
        h = padded_gru(core.gru, gru_input, dones, state["h"])
    if frozen_parent is not None:
      parent, conf = frozen_parent
      return parent + core.motor_residual(h, prop, conf), ReplayFeatures(h, None)
    slow = None
    if core.memory_mode is not None:
      if core.graft is None:
        prop = core.memory.fast(normalized)
      slow = core.memory.replay_sequence(
        normalized, dones, state, evictions, odom_poses
      )
      if graft_parent is not None:
        return graft_parent + core.motor_graft(slow, normalized), ReplayFeatures(
          h, slow
        )
      if core.graft is None:
        h = slow

    staged = None
    beliefs, pace = [], []
    if core.arm == "staged":
      state = {key: state[key] for key in STAGED_STATE_KEYS}
      clips, frames = [], []
      for step, hidden in enumerate(h):
        clip, frame = core._staged_coordinates(hidden, state)
        clips.append(clip)
        frames.append(frame)
        beliefs.append(state["belief"] + 2 * core.belief_update(hidden).tanh())
        pace.append(state["frame"])
        state = core.reset_state(state, dones[step])
      staged = torch.stack(clips), torch.stack(frames)
    mean, _, features = core.action_features(
      prop, h, ref, staged, detach_residual=detach_residual, slow=slow
    )
    if staged is not None:
      features = torch.cat(
        (features, torch.stack(beliefs), torch.stack(pace)[..., None]), -1
      )
    return mean, ReplayFeatures(features, slow)

  def auxiliary(self, rows: slice, features: ReplayFeatures):
    h, slow = features
    obs = cast(TensorDict, self.data[:, rows])
    assert self.last_obs is not None
    indices = observation(obs, ("aux_targets", "indices"))
    target, mask = (
      (None, None) if self.ref_targets is None else self.ref_targets.batch(indices)
    )
    next_obs = torch.cat(
      (
        observation(obs, "critic")[1:, :, 810:874],
        observation(self.last_obs, "critic")[None, rows, 810:874],
      ),
      0,
    )
    physical = observation(obs, ("aux_targets", "physical"))
    memory_loss = h.new_zeros(())
    if slow is not None:
      assert self.slow_targets is not None
      memory_loss = self.aux.memory_loss(slow, physical, indices, self.slow_targets)
      if self.aux.arm != "phys-future":
        return memory_loss
    shared = h[..., :512] if self.core.arm == "staged" else h
    loss = self.aux.core_loss(
      self.core,
      shared,
      indices,
      physical,
      target,
      mask,
      self.storage.actions[:, rows],
      next_obs,
      ~self.storage.dones[:, rows, 0].bool(),
      self.latent_labels[:, rows],
    )
    if self.core.arm == "staged":
      clips, frame, _, age = indices.unbind(-1)
      belief = F.cross_entropy(
        h[..., 512:521].flatten(0, 1), clips.flatten(), reduction="none"
      ).view_as(frame) / math.log(9)
      weights = torch.where(age < 15, 3.0, 1.0)
      pace_error = h[..., 521] - frame
      valid = (age >= STAGED_WARMUP_STEPS) & (pace_error.detach().abs() <= 8)
      pace = F.smooth_l1_loss(
        pace_error, torch.zeros_like(pace_error), reduction="none"
      )
      loss = loss + (
        (belief * weights).sum() / weights.sum()
        + (pace * valid).sum() / valid.sum().clamp_min(1)
      )
    return loss + memory_loss

  def _optimizer_step(self, optimizer, parameters, loss, *other_groups):
    groups = (parameters, *other_groups)
    combined = [parameter for group in groups for parameter in group]
    optimizer.zero_grad(set_to_none=True)
    if self.is_multi_gpu:
      loss = loss + zero_participation(combined)
    loss.backward()
    if self.is_multi_gpu:
      flat = rank_mean(torch.cat([p.grad.flatten() for p in combined]))
      offset = 0
      for parameter in combined:
        size = parameter.numel()
        parameter.grad.copy_(flat[offset : offset + size].view_as(parameter))
        offset += size
    for group in groups:
      nn.utils.clip_grad_norm_(group, self.max_grad_norm)
    optimizer.step()

  def start_lr_decay(self, updates: int) -> None:
    end = self.options.actor_lr_end
    if end is None:
      return
    if end > self.learning_rate:
      raise ValueError("Final actor LR exceeds starting LR")
    self.lr_decay = (self.completed_updates, updates, self.learning_rate, end)

  def apply_lr_ceiling(self) -> None:
    """Set the upcoming update's ceiling, retaining stricter rollback cuts."""
    if self.lr_decay is None:
      return
    start, updates, initial, end = self.lr_decay
    half = updates // 2
    step = self.completed_updates + 1 - start
    progress = min(1.0, max(0, step - half) / (updates - half))
    ceiling = end + (initial - end) * (1 + math.cos(math.pi * progress)) / 2
    self.actor_lr_max = min(self.actor_lr_max, ceiling)
    self._set_learning_rate(self.learning_rate)

  def _set_learning_rate(self, rate: float) -> None:
    rate = min(rate, self.actor_lr_max)
    self.learning_rate = rate
    if self.ppo_kl_limit is None and self.options.critic_lr is None:
      self.critic_optimizer.param_groups[0]["lr"] = rate
    for group in self.actor_optimizer.param_groups:
      group["lr"] = rate * group.get("lr_scale", 1.0)

  def _configure_staged_trunk_group(self, split: bool) -> None:
    groups = self.optimizer.param_groups
    if split == (len(groups) == 2):
      return
    if not split:
      groups.pop()
      groups[0]["params"] = self.actor_parameters
      return

    trunk = list(self.core.trunk.parameters())
    trunk_ids = {id(parameter) for parameter in trunk}
    group = self.optimizer.param_groups[0]
    group["params"] = [p for p in group["params"] if id(p) not in trunk_ids]
    scale = self.options.staged_trunk_lr_scale
    self.optimizer.add_param_group(
      {
        "params": trunk,
        "lr_scale": scale,
        "lr": self.learning_rate * scale,
      }
    )

  @torch.no_grad()
  def begin_staged_ppo(self) -> None:
    """Reset the action distribution and Adam moments for on-policy fine-tuning."""
    self.blind_actor.distribution.std_param.fill_(0.20)
    self.actor_optimizer.state.clear()
    if self.core.arm == "staged" and not self.core.graft:
      self._configure_staged_trunk_group(split=True)
    scratch = self.core.arm in ("blind", "phys-future")
    self.staged_ppo_started = True
    self.adapt_actor_normalizer = False
    self.ppo_kl_limit = self.options.ppo_kl_limit or 0.02
    self.actor_lr_max = self.options.actor_lr_max or (1e-4 if scratch else 3e-5)
    self.critic_optimizer.param_groups[0]["lr"] = self.options.critic_lr or 3e-4
    self._set_learning_rate(self.options.actor_lr or (3e-5 if scratch else 1e-5))

  @torch.no_grad()
  def _rollout_action_kl(self) -> float:
    """Global row-weighted KL from the immutable collection distribution."""
    old = self.storage.distribution_params
    assert old is not None
    distribution = self.blind_actor.distribution
    modes = (False, True) if self.core.graft else (False,)
    totals = self.storage.actions.new_zeros(len(modes) + 1, dtype=torch.float64)
    for rows in self.blocks():
      params = tuple(p[:, rows].double() for p in old)
      for index, live in enumerate(modes):
        mean, _ = self.replay(rows, live_evictions=live)
        distribution.update(mean)
        candidate = tuple(p.double() for p in distribution.params)
        divergence = distribution.kl_divergence(params, candidate)
        totals[index] += divergence.sum()
      totals[-1] += params[0].numel() // params[0].shape[-1]
    if self.is_multi_gpu:
      dist.all_reduce(totals)
    return float(totals[:-1].max() / totals[-1])

  def _actor_snapshot(self):
    # Include nonpersistent buffers, such as pending normalization moments.
    tensors = chain(
      self.blind_actor.parameters(),
      self.blind_actor.buffers(),
      self.aux.parameters(),
      self.aux.buffers(),
    )
    return (
      [(x, x.detach().clone()) for x in tensors],
      deepcopy(self.actor_optimizer.state_dict()),
    )

  @torch.no_grad()
  def _rollback(self, snapshot) -> None:
    tensors, adam = snapshot
    for current, saved in tensors:
      current.copy_(saved)
    self.actor_optimizer.load_state_dict(adam)
    self._set_learning_rate(max(1e-6, adam["param_groups"][0]["lr"] / 2))
    if self.lr_decay is not None:
      self.actor_lr_max = self.learning_rate
    self.rollback_count += 1

  def _ratio(self, actions, mean, rows):
    distribution = self.blind_actor.distribution
    distribution.update(mean)
    log_prob = gaussian_log_prob(actions, mean, distribution.std)
    return (log_prob - self.storage.actions_log_prob[:, rows, 0]).exp().float()

  @torch.no_grad()
  def check_ratio(self, *, max_tol: float | None = None) -> dict[str, float]:
    old_parameters = self.storage.distribution_params
    assert old_parameters is not None
    old_mean = old_parameters[0]
    totals = self.storage.actions_log_prob.new_zeros(5)
    maxima = []
    for rows in self.blocks():
      mean, _ = self.replay(rows)
      ratio = self._ratio(self.storage.actions[:, rows], mean, rows)
      error = (ratio - 1).abs()
      drift = (mean - old_mean[:, rows]).abs()
      # A non-finite stored log probability can also produce a finite ratio of zero.
      finite = error.isfinite() & self.storage.actions_log_prob[:, rows, 0].isfinite()
      error = torch.where(finite, error, torch.inf)
      totals[0] += error.sum(dtype=totals.dtype)
      totals[1] += (error > 1e-3).sum()
      totals[2] += error.numel()
      totals[3] += drift.sum(dtype=totals.dtype)
      totals[4] += drift.numel()
      maxima.append(error.amax())
    maximum = torch.stack(maxima).amax()
    if self.is_multi_gpu:
      dist.all_reduce(totals)
      dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    metrics = torch.stack(
      (
        totals[0] / totals[2],
        totals[1] / totals[2],
        maximum,
        totals[3] / totals[4],
      )
    ).tolist()
    mean_error, outlier_fraction, max_error, mean_action_drift = metrics
    finite = all(math.isfinite(value) for value in metrics)
    if max_tol is not None:
      drifted = max_error >= max_tol
    elif self.core.arm in ("explicit", "hybrid", "staged"):
      drifted = (
        mean_action_drift >= 2e-2 or mean_error >= 1e-1 or outlier_fraction >= 5e-2
      )
    else:
      drifted = mean_action_drift >= 5e-3 or mean_error >= 5e-2 or max_error >= 1.0
    if not finite or drifted:
      raise RuntimeError(
        f"Pre-update PPO replay ratios drifted "
        f"(mean action drift {mean_action_drift:.8g}, "
        f"mean error {mean_error:.8g}, max error {max_error:.8g}, "
        f"fraction above 1e-3 {outlier_fraction:.8g}, strict max {max_tol})"
      )
    return {
      "preupdate_mean_action_drift": mean_action_drift,
      "preupdate_ratio_mean_error": mean_error,
      "preupdate_ratio_max_error": max_error,
      "preupdate_ratio_gt_1e3_frac": outlier_fraction,
    }

  def _encoder_parameters(self) -> list[nn.Parameter]:
    params = []
    if self.core.recurrent and self.core.arm not in DETACHED:
      params.extend(self.core.gru.parameters())
    if self.core.arm == "reset-residual":
      params.extend(self.core.input_encoder.parameters())
    if self.core.memory_mode is not None:
      params.extend(self.core.memory.chunk_encoder.parameters())
    return [p for p in params if p.requires_grad]

  def grad_weight(self, policy, auxiliary) -> float:
    parameters = self._encoder_parameters()
    if not parameters or not auxiliary.requires_grad:
      return self.options.aux_weight
    gp = gradients(policy, parameters)
    ga = gradients(auxiliary, parameters)
    p_norm, a_norm = gp.norm(), ga.norm()
    cosine = (gp @ ga) / (p_norm * a_norm).clamp_min(1e-8)
    self.last_grad_metrics = {
      "g_main_norm": float(p_norm),
      "g_aux_norm": float(a_norm),
      "g_cos": float(cosine),
    }
    if self.options.aux_grad_cap:
      cap = 0.25 if self.options.blind_dagger else 0.30
      return min(0.1, cap * float(p_norm / (a_norm + 1e-8)))
    return self.options.aux_weight

  def _critic_step(self, rows: slice) -> torch.Tensor:
    st = self.storage
    values = self.blind_critic(st.observations[:, rows])
    loss = (values - st.returns[:, rows]).square()
    if self.use_clipped_value_loss:
      clipped = st.values[:, rows] + (values - st.values[:, rows]).clamp(
        -self.clip_param, self.clip_param
      )
      loss = loss.maximum((clipped - st.returns[:, rows]).square())
    loss = loss.mean()
    self._optimizer_step(
      self.critic_optimizer, self.value_parameters, self.value_loss_coef * loss
    )
    return loss.detach()

  def _warm_update(self) -> dict[str, float]:
    st = self.storage
    returns = st.returns.double()
    residual = st.values.double() - returns
    _, mean, second, var = population_moments(torch.cat((returns, residual), -1))
    metrics = {
      "critic_pre_ev": float(1 - var[1] / var[0].clamp_min(1e-12)),
      "critic_pre_mse": float(second[1]),
      "critic_pre_bias": float(mean[1]),
      "return_mean": float(mean[0]),
      "return_std": float(var[0].sqrt()),
    }
    losses = [
      self._critic_step(rows)
      for _ in range(self.num_learning_epochs)
      for rows in self.blocks()
    ]
    metrics["value"] = float(rank_mean(torch.stack(losses).mean()))
    self.commit()
    st.clear()
    self.completed_updates += 1
    return metrics

  def _surrogate(self, rows: slice, mean: torch.Tensor) -> torch.Tensor:
    st = self.storage
    ratio = self._ratio(st.actions[:, rows], mean, rows)
    advantage = st.advantages[:, rows, 0]
    if self.normalize_advantage_per_mini_batch:
      advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    return -torch.minimum(
      ratio * advantage,
      ratio.clamp(1 - self.clip_param, 1 + self.clip_param) * advantage,
    ).mean()

  @property
  def anchor_active(self) -> bool:
    return (
      self.options.moe_stage == "anchor"
      and self.polish_updates < self.anchor_duration
      and self.anchor_lambda0 != 0.0
    )

  @property
  def anchor_duration(self) -> int:
    return round(self.options.anchor_decay_frac * self.options.moe_updates)

  @property
  def anchor_weight_sched(self) -> float:
    if not self.anchor_active:
      return 0.0
    assert self.anchor_lambda0 is not None
    angle = math.pi * self.polish_updates / self.anchor_duration
    return self.anchor_lambda0 * (1 + math.cos(angle)) / 2

  def _anchor_gradients(self, rows: slice, mean: torch.Tensor, policy: torch.Tensor):
    error = (mean - self.anchor_labels[:, rows]) / (self.label_stats["std"] + 1e-4)
    imitation = F.smooth_l1_loss(error, torch.zeros_like(error))
    gp = gradients(policy, self.mean_params)
    gi = gradients(imitation, self.mean_params)
    p, i = gp.norm(), gi.norm()
    cosine = (gp @ gi) / (p * i).clamp_min(1e-8)
    return imitation, p, i, cosine

  def _calibrate_anchor(self) -> None:
    if not self.label_stats:
      count, _, _, var = population_moments(self.anchor_labels)
      self.label_stats = {"std": var.sqrt().float(), "count": count}
      self.label_stats_source = "first_rollout_t0"
    # All blocks must see the collection weights, before any Adam step.
    ratios = []
    for rows in self.blocks():
      mean, _ = self.replay(rows)
      policy = self._surrogate(rows, mean)
      _, p, i, _ = self._anchor_gradients(rows, mean, policy)
      ratios.append(float(p / (i + 1e-8)))
    self.anchor_lambda0 = min(
      16.0, self.options.anchor_grad_target * statistics.median(ratios)
    )

  def _anchor_loss(self, rows: slice, mean: torch.Tensor, policy: torch.Tensor):
    imitation, p, i, cosine = self._anchor_gradients(rows, mean, policy)
    scheduled = self.anchor_weight_sched
    cap = self.options.anchor_grad_cap * p / (i + 1e-8)
    weight = cap.clamp_max(scheduled).detach()
    self.anchor_metrics.append(
      torch.stack(
        (
          imitation.detach(),
          weight,
          (cap < scheduled).float(),
          p,
          i,
          weight * i / p.clamp_min(1e-8),
          cosine,
        )
      )
    )
    return weight * imitation

  def _anchor_summary(self, accepted: int) -> dict[str, float]:
    names = (
      "imitation",
      "imitation_weight",
      "anchor_cap_frac",
      "g_ppo_norm",
      "g_imit_norm",
      "g_weighted_ratio",
      "g_cos",
    )
    metrics: dict[str, float] = {name: 0.0 for name in names}
    metrics["anchor_lambda0"] = self.anchor_lambda0 or 0.0
    metrics["anchor_weight_sched"] = self.anchor_weight_sched
    metrics["g_weighted_ratio_max"] = 0.0
    if self.anchor_metrics:
      rows = rank_mean(torch.stack(self.anchor_metrics))
      metrics.update(zip(names, rows.mean(0).tolist(), strict=True))
      metrics["g_weighted_ratio_max"] = float(rows[:, 5].max())
      rejected = rows[accepted * self.num_mini_batches :]
      if len(rejected):
        for key, value in zip(names, rejected.mean(0).tolist(), strict=True):
          metrics[f"rejected_{key}"] = value
    if self.label_stats:
      std = self.label_stats["std"]
      metrics.update(
        label_count=float(self.label_stats["count"]),
        label_std_min=float(std.min()),
        label_std_mean=float(std.mean()),
        label_std_max=float(std.max()),
      )
    return metrics

  def _actor_step(self, rows: slice, parameters: list[nn.Parameter], first: bool):
    st = self.storage
    mean, h = self.replay(rows)
    policy = self._surrogate(rows, mean)
    current = self.blind_actor.distribution
    entropy = current.entropy.mean()
    with torch.no_grad():
      assert st.distribution_params is not None
      old = tuple(p[:, rows] for p in st.distribution_params)
      kl = rank_mean(current.kl_divergence(old, current.params).mean())
      if (
        self.ppo_kl_limit is None
        and self.lr_decay is None
        and self.schedule == "adaptive"
      ):
        if kl > self.desired_kl * 2:
          self._set_learning_rate(max(1e-5, self.learning_rate / 1.5))
        elif 0 < kl < self.desired_kl / 2:
          self._set_learning_rate(self.learning_rate * 1.5)
    aux = policy.new_zeros(())
    beta = self.options.aux_weight
    if self.estimator_optimizer is None and self.options.moe_stage is None:
      aux = self.auxiliary(rows, h)
      if first or self.options.aux_grad_cap:
        beta = self.grad_weight(policy, aux)
    loss = policy - self.entropy_coef * entropy + beta * aux
    if self.anchor_active:
      loss = loss + self._anchor_loss(rows, mean, policy)
    self._optimizer_step(self.actor_optimizer, parameters, loss)
    if self.options.moe_stage in ("ppo", "anchor"):
      lo, hi = self.options.action_std_min, self.options.action_std_max
      assert lo is not None and hi is not None
      with torch.no_grad():
        std = current.std_param.clamp_(lo, hi)
        self.std_bound_hits += int(((std == lo) | (std == hi)).sum())
    elif self.staged_ppo_started and self.polish_updates < 10:
      with torch.no_grad():
        current.std_param.clamp_(0.15, 0.25)
    return torch.stack((policy.detach(), entropy.detach(), aux.detach(), kl))

  def update(self) -> dict[str, float]:
    if self.options.moe_stage == "warm":
      return self._warm_update()
    self.last_grad_metrics = dict(g_main_norm=0.0, g_aux_norm=0.0, g_cos=0.0)
    ratio_metrics = self.check_ratio()
    self.std_bound_hits = 0
    self.anchor_metrics.clear()
    if self.anchor_active and self.anchor_lambda0 is None:
      self._calibrate_anchor()
    params = [p for p in self.actor_parameters if p.requires_grad]
    initial = [p.detach().clone() for p in params]
    limit = self.ppo_kl_limit
    proposals: list[float] = []
    accepted = 0
    accepted_kl = 0.0
    active = True
    values, losses = [], []
    for _ in range(self.num_learning_epochs):
      snapshot = self._actor_snapshot() if active and limit is not None else None
      for rows in self.blocks():
        if active:
          losses.append(self._actor_step(rows, params, not losses))
        values.append(self._critic_step(rows))
      if not active:
        continue
      if limit is not None:
        proposed = self._rollout_action_kl()
        proposals.append(proposed)
        if not math.isfinite(proposed) or proposed > limit:
          self._rollback(snapshot)
          active = False
          accepted_kl = self._rollout_action_kl()
          if not math.isfinite(accepted_kl) or accepted_kl > limit:
            raise RuntimeError(f"Restored rollout KL exceeds limit: {accepted_kl}")
          continue
        accepted_kl = proposed
      accepted += 1

    diagnostics = {}
    if limit is None:
      diagnostics = self.update_separate()
    else:
      if active and max(proposals) < limit / 4:
        self._set_learning_rate(self.learning_rate * 1.2)
      self.zero_accept_streak = 0 if accepted else self.zero_accept_streak + 1
      if self.options.moe_stage == "anchor":
        diagnostics.update(self._anchor_summary(accepted))
      if self.options.moe_stage:
        std = self.blind_actor.distribution.std_param.detach()
        diagnostics.update(
          std_min=float(std.min()),
          std_mean=float(std.mean()),
          std_max=float(std.max()),
          std_bound_hits=self.std_bound_hits,
          max_accepted_kl=max(proposals[:accepted], default=0.0),
          rejected_epochs=len(proposals) - accepted,
          zero_accept_streak=self.zero_accept_streak,
        )
      self.polish_updates += 1
      diagnostics.update(
        accepted_kl=accepted_kl,
        proposed_kl=proposals[-1],
        learning_gate_failed=int(self.zero_accept_streak >= 3),
      )
    delta = (
      torch.stack(
        [
          (p.detach() - old).square().sum()
          for p, old in zip(params, initial, strict=True)
        ]
      )
      .sum()
      .sqrt()
    )
    self.commit()
    self.storage.clear()
    self.completed_updates += 1
    policy, entropy, aux, kl = torch.stack(losses).mean(0).tolist()
    return {
      "value": float(torch.stack(values).mean()),
      "surrogate": policy,
      "entropy": entropy,
      "aux": aux,
      "kl": kl,
      "accepted_epochs": accepted,
      "rollback_count": self.rollback_count,
      "actor_lr": self.learning_rate,
      "actor_l2_delta": float(delta),
      **self.last_grad_metrics,
      **diagnostics,
      **ratio_metrics,
    }

  def update_separate(self) -> dict[str, float]:
    metrics = {}
    if self.estimator_optimizer is not None:
      fixed = next(self.blocks())
      with torch.no_grad():
        old, _ = self.replay(fixed)
      losses = []
      for rows in self.blocks():
        _, h = self.replay(rows)
        loss = self.auxiliary(rows, h)
        self._optimizer_step(self.estimator_optimizer, self.estimator_parameters, loss)
        losses.append(loss.detach())
      with torch.no_grad():
        new, _ = self.replay(fixed)
        std = self.blind_actor.distribution.std
        metrics["estimator_action_kl"] = float(
          ((new - old).square() / (2 * std.square())).sum(-1).mean()
        )
      metrics["estimator_loss"] = float(torch.stack(losses).mean())
    if self.odom_optimizer is not None:
      losses = [self._update_odometry(rows) for rows in self.blocks()]
      metrics["odometry_loss"] = float(torch.stack(losses).mean())
    metrics.update(self.update_bayes())
    return metrics

  def update_bayes(self) -> dict[str, float]:
    if self.bayes is None or self.bayes_optimizer is None:
      return {}
    x = observation(self.data, "actor").flatten(0, 1)
    indices = observation(self.data, ("aux_targets", "indices")).flatten(0, 1)
    rows = torch.randint(
      len(x), (min(2048, len(x)),), device=x.device, generator=self.action_rng
    )
    shuffle = torch.randperm(rows.numel(), device=x.device, generator=self.action_rng)
    loss = self.bayes.fit_loss(self.core.normalizer(x[rows]), indices[rows], shuffle)
    self._optimizer_step(self.bayes_optimizer, list(self.bayes.parameters()), loss)
    return {"bayes_emission_loss": float(loss.detach())}

  def _update_odometry(self, rows: slice) -> torch.Tensor:
    assert self.last_obs is not None and self.odom_optimizer is not None
    odometer = self.core.memory.odometer
    obs = cast(TensorDict, self.data[:, rows])
    raw = torch.cat(
      (
        observation(obs, "actor"),
        observation(self.last_obs, "actor")[None, rows],
      ),
      0,
    )
    physical = torch.cat(
      (
        observation(obs, ("aux_targets", "physical")),
        observation(self.last_obs, ("aux_targets", "physical"))[None, rows],
      ),
      0,
    )
    target = planar_target(physical)
    dones = self.storage.dones[:, rows, 0].bool()
    state = {
      name: value[rows]
      for name, value in self.rollout_state.items()
      if name.startswith("odom_")
    }
    poses, contacts = odometer.training_sequence(raw, state, dones)
    loss = odometry_loss(poses, target, contacts, physical[..., 43:45], dones)
    self._optimizer_step(self.odom_optimizer, self.odom_parameters, loss)
    return loss.detach()

  def broadcast_parameters(self) -> None:
    for tensor in chain(
      self.blind_actor.state_dict().values(),
      self.blind_critic.state_dict().values(),
      self.aux.state_dict().values(),
    ):
      dist.broadcast(tensor, src=0)
    if self.bayes is not None:
      for tensor in self.bayes.state_dict().values():
        dist.broadcast(tensor, src=0)

  def save(self) -> dict:
    data = super().save()
    if self.options.moe_stage:
      data.update(
        moe_stage=self.options.moe_stage,
        moe_start=self.moe_start,
        moe_updates=self.options.moe_updates,
        warm_stage_meta=self.warm_stage_meta,
      )
      if self.options.moe_stage == "anchor":
        data.update(
          anchor_lambda0=self.anchor_lambda0,
          label_stats=self.label_stats,
          label_stats_source=self.label_stats_source,
        )
    data.update(
      t0_preview=self.core.t0_preview,
      critic_optimizer_state_dict=self.critic_optimizer.state_dict(),
      guard={
        "lr_decay": self.lr_decay,
        "limit": self.ppo_kl_limit,
        "actor_lr_max": self.actor_lr_max,
        "rollback_count": self.rollback_count,
        "zero_accept_streak": self.zero_accept_streak,
        "polish_updates": self.polish_updates,
        "adapt_actor_normalizer": self.adapt_actor_normalizer,
      },
      aux_state_dict=self.aux.state_dict(),
      completed_updates=self.completed_updates,
      staged_ppo_started=self.staged_ppo_started,
      estimator_optimizer=(
        self.estimator_optimizer.state_dict() if self.estimator_optimizer else None
      ),
      odom_optimizer=self.odom_optimizer.state_dict() if self.odom_optimizer else None,
      bayes=self.bayes.state_dict() if self.bayes else None,
      bayes_optimizer=self.bayes_optimizer.state_dict()
      if self.bayes_optimizer
      else None,
    )
    return data

  @torch.no_grad()
  def _load_moe(self, data: dict, restore: bool) -> None:
    stage = self.options.moe_stage
    if self.anchor_teacher is not None:
      self.anchor_teacher.reset()
    if restore:
      if data.get("moe_stage") != stage:
        raise ValueError("Interrupted resume requires the original MoE stage")
      self.moe_start = data["moe_start"]
      self.options.moe_updates = data["moe_updates"]
      self.warm_stage_meta = data["warm_stage_meta"]
      if stage == "anchor":
        self.anchor_lambda0 = data["anchor_lambda0"]
        self.label_stats = data["label_stats"]
        self.label_stats_source = data["label_stats_source"]
      return

    self.moe_start = self.completed_updates
    if stage == "warm":
      for key, value in self.blind_actor.state_dict().items():
        if not torch.equal(value, data["actor_state_dict"][key].to(value.device)):
          raise ValueError(f"MoE parent mismatch at {key}")
      assert self.options.init_action_std is not None
      self.blind_actor.distribution.std_param.fill_(self.options.init_action_std)
      ranks = data.get("infos", {}).get("ranks")
      if ranks and "label_stats" in ranks[0]:
        self.warm_stage_meta["label_stats"] = ranks[0]["label_stats"]
      return

    if (
      data.get("moe_stage") != "warm"
      or data["moe_start"] + data["moe_updates"] != self.completed_updates
    ):
      raise ValueError("MoE PPO requires a completed warm checkpoint")
    self.warm_stage_meta = data["warm_stage_meta"]
    self.critic_optimizer.load_state_dict(data["critic_optimizer_state_dict"])
    self.critic_optimizer.param_groups[0]["lr"] = self.options.critic_lr
    if stage == "anchor" and "label_stats" in self.warm_stage_meta:
      self.label_stats = self.warm_stage_meta["label_stats"]
      self.label_stats_source = "checkpoint"
    self.start_lr_decay(self.options.moe_updates)

  def _split_legacy_adam(self, adam: dict) -> tuple[dict, dict]:
    # The old first group ended with the critic, even with a separate trunk.
    first, *trunk = adam["param_groups"]
    boundary = len(first["params"]) - len(self.value_parameters)
    actor = {**first, "params": first["params"][:boundary]}
    critic = {**first, "params": first["params"][boundary:]}
    ids = set(critic["params"])
    state = adam["state"]
    return (
      {
        "param_groups": [actor, *trunk],
        "state": {k: v for k, v in state.items() if k not in ids},
      },
      {"param_groups": [critic], "state": {k: v for k, v in state.items() if k in ids}},
    )

  def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
    restore = load_cfg is None or load_cfg.get("optimizer", False)
    if (
      not restore
      and self.core.t0_preview != "none"
      and loaded_dict.get("t0_preview", "none") == "none"
    ):
      # A continuation may add precisely this one parameter to a legacy T0.
      # Preserve strict loading for every inherited actor and critic tensor.
      actor_state = dict(loaded_dict["actor_state_dict"])
      actor_state["core.preview_projection.weight"] = torch.zeros_like(
        self.core.preview_projection.weight
      )
      loaded_dict = {**loaded_dict, "actor_state_dict": actor_state}
    else:
      self.options.validate_preview(loaded_dict)
    self.staged_ppo_started = loaded_dict.get("staged_ppo_started", False)
    if self.core.arm == "staged" and not self.core.graft:
      self._configure_staged_trunk_group(split=self.staged_ppo_started)
    if restore:
      if "critic_optimizer_state_dict" in loaded_dict:
        critic = loaded_dict["critic_optimizer_state_dict"]
        guard = loaded_dict["guard"]
        self.lr_decay = guard.get("lr_decay")
        self.ppo_kl_limit = guard["limit"]
        self.actor_lr_max = guard["actor_lr_max"]
        self.rollback_count = guard["rollback_count"]
        self.zero_accept_streak = guard["zero_accept_streak"]
        self.polish_updates = guard["polish_updates"]
        self.adapt_actor_normalizer = (
          guard["adapt_actor_normalizer"] and not self.options.freeze_actor_normalizer
        )
      else:
        actor, critic = self._split_legacy_adam(loaded_dict["optimizer_state_dict"])
        loaded_dict = {**loaded_dict, "optimizer_state_dict": actor}
      self.critic_optimizer.load_state_dict(critic)
    result = super().load(loaded_dict, load_cfg, strict)
    if self.staged_ppo_started and self.core.arm == "staged" and not self.core.graft:
      self.ppo_kl_limit = self.ppo_kl_limit or 0.02
      self.adapt_actor_normalizer = False
      self.actor_optimizer.param_groups[1]["lr_scale"] = (
        self.options.staged_trunk_lr_scale
      )
      if not restore or "guard" not in loaded_dict:
        self.actor_lr_max = self.options.actor_lr_max or 3e-5
      self._set_learning_rate(self.learning_rate)
    self.aux.load_state_dict(loaded_dict["aux_state_dict"], strict=strict)
    self.completed_updates = loaded_dict["completed_updates"]
    self.blind_actor.reset()
    if self.options.moe_stage:
      self._load_moe(loaded_dict, restore)
    if not restore:
      return result
    if self.estimator_optimizer is not None and loaded_dict["estimator_optimizer"]:
      self.estimator_optimizer.load_state_dict(loaded_dict["estimator_optimizer"])
    if self.odom_optimizer is not None and loaded_dict["odom_optimizer"]:
      self.odom_optimizer.load_state_dict(loaded_dict["odom_optimizer"])
    if self.bayes is not None and loaded_dict.get("bayes") is not None:
      self.bayes.load_state_dict(loaded_dict["bayes"])
      assert self.bayes_optimizer is not None
      self.bayes_optimizer.load_state_dict(loaded_dict["bayes_optimizer"])
    return result


class BlindTrackingRunner(MjlabOnPolicyRunner):
  @property
  def blind_algorithm(self) -> BlindAuxPPO:
    return cast(BlindAuxPPO, self.alg)

  def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):
    super().learn(
      num_learning_iterations,
      init_at_random_ep_len=init_at_random_ep_len
      and not self.blind_algorithm.options.full,
    )

  def save_dagger_stage(self, path: Path, infos: dict) -> None:
    """Pair the resumable checkpoint and its unassisted sensor-only actor."""
    self.save(str(path), infos)
    export_actor(self.blind_algorithm.core, path.with_name(f"{path.stem}_actor.pt"))

  def save_atomic(self, path: Path, infos: dict) -> None:
    temp = path.with_suffix(".tmp")
    self.save(str(temp), infos)
    temp.replace(path)

  def export_policy_to_jit(self, path: str, filename: str = "policy.pt") -> None:
    export_actor(self.blind_algorithm.core, Path(path) / filename)


def gaussian_log_prob(
  actions: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
  # Accurate summation matters when testing ratios near unity across GEMM shapes.
  scale = std.double()
  return (
    -0.5 * ((actions.double() - mean.double()) / scale).square() - scale.log()
  ).sum(-1)
