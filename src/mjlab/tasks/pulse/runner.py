"""Online action distillation from fresh student rollouts."""

from collections import defaultdict, deque
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Protocol, cast

import torch
from tensordict import TensorDict
from torch import nn
from torch.distributed import all_reduce, get_rank, get_world_size, is_initialized
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

from mjlab.envs.types import VecEnvStepReturn

from .env_cfg import pulse_observations
from .model import OBS_GROUPS, PulseModel, sample_latent


@dataclass
class PulseRunnerCfg:
  num_steps_per_env: int = 64
  batch_size: int = 3072
  """Target number of transitions per minibatch, using complete env rollouts."""
  num_epochs: int = 2
  max_iterations: int = 50_000
  learning_rate: float = 5e-4
  smoothness_coef: float = 0.005
  kl_start: float = 0.01
  kl_end: float = 0.001
  kl_anneal_start_samples: int = 2_500_000_000
  kl_anneal_end_samples: int = 5_000_000_000
  save_interval: int = 1000
  compile_update: bool = True
  """Compile the CUDA minibatch forward and backward with TorchInductor."""

  def __post_init__(self) -> None:
    if self.num_steps_per_env < 1 or self.batch_size < self.num_steps_per_env:
      raise ValueError("Require 1 <= num_steps_per_env <= batch_size")
    if min(self.num_epochs, self.max_iterations, self.save_interval) < 1:
      raise ValueError("num_epochs, max_iterations, and save_interval must be positive")
    if not 0 <= self.kl_anneal_start_samples < self.kl_anneal_end_samples:
      raise ValueError("Require 0 <= kl_anneal_start_samples < kl_anneal_end_samples")


class PulseEnv(Protocol):
  """A vector environment returning post-reset observations and extras['log']."""

  def step(self, action: torch.Tensor) -> VecEnvStepReturn: ...


def _save_checkpoint(state: dict, path: Path) -> None:
  # An interruption during write leaves the previous checkpoint intact.
  staging = path.with_suffix(".tmp")
  torch.save(state, staging)
  staging.replace(path)


class _DistillationLoss(nn.Module):
  def __init__(self, model: PulseModel, smoothness_coef: float) -> None:
    super().__init__()
    self.model = model
    self.smoothness_coef = smoothness_coef

  def forward(
    self,
    prop: torch.Tensor,
    action_history: torch.Tensor,
    task: torch.Tensor,
    teacher_actions: torch.Tensor,
    consecutive: torch.Tensor,
    kl_weight: torch.Tensor,
    smoothness_scale: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Compute the PULSE distillation losses for a rollout minibatch.

    Let ``T`` be the number of rollout steps and ``B`` the number of environments
    in the local minibatch. The index :math:`i` runs over the :math:`N = TB`
    transitions, and :math:`k` indexes latent dimensions. The student action
    :math:`\hat a_i` is decoded from a posterior sample, and :math:`a_i` is the
    teacher action.
    The diagonal Gaussian posterior :math:`q` and prior :math:`p` have means
    :math:`\mu^q, \mu^p` and log variances :math:`\ell^q, \ell^p`.

    .. math::

        \begin{aligned}
        L_{\mathrm{action}} &= \frac{1}{N} \sum_i \|\hat a_i - a_i\|_2^2, \\
        L_{\mathrm{KL}} &= \frac{1}{2N} \sum_{i,k} \Bigl[
            \ell^p_{ik} - \ell^q_{ik} + e^{\ell^q_{ik} - \ell^p_{ik}}
            + (\mu^q_{ik} - \mu^p_{ik})^2 e^{-\ell^p_{ik}} - 1 \Bigr], \\
        L_{\mathrm{smooth}} &= s \sum_i m_i \|\mu^q_i - \mu^q_{i^-}\|_2^2, \\
        L &= L_{\mathrm{action}} + \lambda_{\mathrm{smooth}} L_{\mathrm{smooth}}
            + \lambda_{\mathrm{KL}} L_{\mathrm{KL}}.
        \end{aligned}

    Here :math:`i^-` is the preceding step in the same environment and
    :math:`\lambda_{\mathrm{smooth}}` is ``self.smoothness_coef``. Row 0 of each
    observation tensor supplies the preceding observation when the episode
    continues across a rollout boundary.

    Args:
      prop: Proprioceptive history for the posterior, prior, and decoder.
        Shape ``(T + 1, B, history, prop_dim)``.
      action_history: Previously applied student actions used by the posterior.
        Shape ``(T + 1, B, history, action_dim)``.
      task: Reference motion geometry, timestamps, and tracking mode used by
        the posterior. Shape ``(T + 1, B, reference_frames, task_dim)``.
      teacher_actions: Teacher action targets of shape ``(T, B, action_dim)``.
        Row ``t`` is the target for observation row ``t + 1``.
      consecutive: Boolean mask :math:`m_i` of shape ``(T, B)``. Entry
        ``[t, b]`` is true if observation rows ``t`` and ``t + 1`` for
        environment ``b`` are consecutive steps in the same episode.
      kl_weight: Scalar tensor with the scheduled KL coefficient
        :math:`\lambda_{\mathrm{KL}}`.
      smoothness_scale: Scalar normalization factor :math:`s`. The runner
        divides the number of workers by the global count of valid pairs,
        with a minimum denominator of one.

    Returns:
      A scalar loss for backpropagation and a detached tensor of shape ``(4,)``
      for logging. The entries are the weighted total, action loss, KL loss,
      and smoothness loss, in that order. The individual terms are reported
      before applying their coefficients.
    """
    mean, log_var = self.model.encode(
      prop.flatten(0, 1), action_history.flatten(0, 1), task.flatten(0, 1)
    )
    mean = mean.reshape(*prop.shape[:2], -1)
    log_var = log_var.reshape_as(mean)[1:]
    prior_mean, prior_log_var = self.model.motor.prior(prop[1:])
    latent = sample_latent(mean[1:], log_var)
    actions = self.model.motor.decode(prop[1:], latent)

    action_loss = (actions - teacher_actions).square().sum(-1).mean()
    # KL(posterior || prior) for diagonal Gaussians.
    kl_loss = (
      0.5
      * (
        prior_log_var
        - log_var
        + (log_var - prior_log_var).exp()
        + (mean[1:] - prior_mean).square() * (-prior_log_var).exp()
        - 1
      )
      .sum(-1)
      .mean()
    )
    mean_delta = (mean[1:] - mean[:-1]).square().sum(-1)
    smoothness_loss = (mean_delta * consecutive).sum() * smoothness_scale
    loss = action_loss + self.smoothness_coef * smoothness_loss + kl_weight * kl_loss
    return loss, torch.stack((loss, action_loss, kl_loss, smoothness_loss)).detach()


class PulseRunner:
  """Distill teacher actions on states visited by the current student."""

  def __init__(
    self,
    env: PulseEnv,
    model: PulseModel,
    teacher: nn.Module,
    observations: TensorDict,
    cfg: PulseRunnerCfg,
    log_dir: Path,
  ) -> None:
    self.env = env
    self.model = model
    self.teacher = teacher.eval().requires_grad_(False)
    self.cfg = cfg
    self.log_dir = log_dir
    self.optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    self.iteration = 0
    self.num_samples = 0

    self.observations = observations.select(*OBS_GROUPS)
    self.num_envs = self.observations.batch_size[0]
    self.device = self.observations["actor"].device
    initialized = is_initialized()
    self.rank = get_rank() if initialized else 0
    self.world_size = get_world_size() if initialized else 1
    minibatch_loss: nn.Module = _DistillationLoss(model, cfg.smoothness_coef)
    if cfg.compile_update and self.device.type == "cuda":
      # Fixed rollout and tail shapes compile separately. Keep DDP and Adam eager.
      minibatch_loss.compile(dynamic=False)
    if self.world_size > 1:
      minibatch_loss = DistributedDataParallel(
        minibatch_loss,
        device_ids=[self.device] if self.device.type == "cuda" else None,
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
        static_graph=True,
      )
    self.minibatch_loss = minibatch_loss
    steps = cfg.num_steps_per_env
    # Row zero carries the previous rollout's last observation. Consecutive
    # masks whether it belongs to the same episode as the first new observation.
    self.rollout_observations = TensorDict(
      {
        key: obs.new_empty((steps + 1, *obs.shape))
        for key, obs in self.observations.items()
      },
      batch_size=(steps + 1, self.num_envs),
      device=self.device,
    )
    self.rollout_observations[-1] = self.observations
    self.teacher_actions = self.observations["actor"].new_empty(
      (steps, self.num_envs, model.motor.num_actions)
    )
    self.consecutive = torch.empty(
      (steps, self.num_envs), device=self.device, dtype=torch.bool
    )
    self._has_previous = torch.zeros(
      self.num_envs, device=self.device, dtype=torch.bool
    )
    self._episode_lengths = torch.zeros_like(self._has_previous, dtype=torch.long)
    self._recent_episode_lengths: deque[int] = deque(maxlen=100)

  @property
  def kl_weight(self) -> float:
    cfg = self.cfg
    fraction = (self.num_samples - cfg.kl_anneal_start_samples) / (
      cfg.kl_anneal_end_samples - cfg.kl_anneal_start_samples
    )
    return cfg.kl_start + min(1.0, max(0.0, fraction)) * (cfg.kl_end - cfg.kl_start)

  @torch.no_grad()
  def collect_rollout(self) -> dict[str, float]:
    self.model.eval()
    self.rollout_observations[0] = self.rollout_observations[-1]
    # Match ScaleTrack's rank-zero statistics and read episode lengths once per rollout.
    completed_lengths = (
      torch.empty_like(self.consecutive, dtype=torch.long) if self.rank == 0 else None
    )
    motion_metrics: defaultdict[str, list[float]] = defaultdict(list)
    for step in range(self.cfg.num_steps_per_env):
      observations = self.observations
      self.rollout_observations[step + 1] = observations
      self.consecutive[step].copy_(self._has_previous)
      self.teacher_actions[step].copy_(self.teacher(observations))
      actions = self.model.act(observations, sample=True)
      next_obs, _, terminated, truncated, extras = self.env.step(actions)
      self.observations = pulse_observations(next_obs, self.num_envs)
      done = terminated | truncated
      self._has_previous = ~done
      if completed_lengths is not None:
        self._episode_lengths.add_(1)
        completed_lengths[step] = torch.where(done, self._episode_lengths, 0)
        self._episode_lengths.masked_fill_(done, 0)
        for name, value in extras["log"].items():
          if name.startswith("Metrics/motion/"):
            motion_metrics[name].append(value)
    self.num_samples += self.num_envs * self.cfg.num_steps_per_env * self.world_size
    if completed_lengths is None:
      return {}
    self._recent_episode_lengths.extend(
      completed_lengths[completed_lengths > 0].tolist()
    )
    metrics = {name: mean(values) for name, values in motion_metrics.items()}
    if self._recent_episode_lengths:
      metrics["Train/mean_episode_length"] = mean(self._recent_episode_lengths)
    return metrics

  def update(self) -> dict[str, float]:
    self.model.train()
    envs_per_batch = min(
      self.num_envs, self.cfg.batch_size // self.cfg.num_steps_per_env
    )
    kl_weight = self.teacher_actions.new_tensor(self.kl_weight)
    totals = torch.zeros(4, device=self.device)
    valid_per_env = self.consecutive.sum(dim=0)
    for _ in range(self.cfg.num_epochs):
      order = torch.randperm(self.num_envs, device=self.device)
      env_batches = order.split(envs_per_batch)
      ordered_counts = F.pad(valid_per_env[order], (0, -self.num_envs % envs_per_batch))
      valid_counts = ordered_counts.reshape(-1, envs_per_batch).sum(dim=1)
      if self.world_size > 1:
        # One collective per epoch for every minibatch's same-episode pair count.
        all_reduce(valid_counts)
      # DDP averages gradients, so scale each local sum by world_size / global count.
      smoothness_scales = self.world_size / valid_counts.clamp_min(1)
      for env_ids, smoothness_scale in zip(
        env_batches, smoothness_scales.unbind(), strict=True
      ):
        obs = cast(TensorDict, self.rollout_observations[:, env_ids])
        self.optimizer.zero_grad(set_to_none=True)
        loss, losses = self.minibatch_loss(
          obs["actor"],
          obs["action"],
          obs["actor_task"],
          self.teacher_actions[:, env_ids],
          self.consecutive[:, env_ids],
          kl_weight,
          smoothness_scale,
        )
        loss.backward()
        self.optimizer.step()
        totals += losses * len(env_ids)
    self.iteration += 1
    if self.world_size > 1:
      all_reduce(totals)
    keys = ("loss", "action_loss", "kl_loss", "smoothness_loss")
    means = (totals / (self.num_envs * self.cfg.num_epochs * self.world_size)).tolist()
    return dict(zip(keys, means, strict=True))

  def learn(self) -> None:
    writer = SummaryWriter(log_dir=str(self.log_dir)) if self.rank == 0 else None
    with writer if writer is not None else nullcontext():
      while self.iteration < self.cfg.max_iterations:
        start = perf_counter()
        rollout_metrics = self.collect_rollout()
        metrics = self.update()
        if writer is not None:
          metrics["kl_weight"] = self.kl_weight
          metrics["samples_per_second"] = (
            self.num_envs
            * self.cfg.num_steps_per_env
            * self.world_size
            / (perf_counter() - start)
          )
          for name, value in metrics.items():
            writer.add_scalar(f"pulse/{name}", value, self.num_samples)
          for name, value in rollout_metrics.items():
            writer.add_scalar(name, value, self.num_samples)
          print(
            f"[PULSE] iteration {self.iteration}/{self.cfg.max_iterations}, "
            f"samples {self.num_samples:,}, action {metrics['action_loss']:.4f}, "
            f"KL {metrics['kl_loss']:.4f}, smoothness {metrics['smoothness_loss']:.4f}, "
            f"{metrics['samples_per_second']:.0f} samples/s",
            flush=True,
          )
        if (
          self.iteration % self.cfg.save_interval == 0
          or self.iteration == self.cfg.max_iterations
        ):
          self.save()

  def save(self) -> None:
    if self.rank != 0:
      return
    self.log_dir.mkdir(parents=True, exist_ok=True)
    _save_checkpoint(
      {
        "model_state_dict": self.model.state_dict(),
        "optimizer_state_dict": self.optimizer.state_dict(),
        "iteration": self.iteration,
        "num_samples": self.num_samples,
      },
      self.log_dir / f"model_{self.iteration}.pt",
    )
    _save_checkpoint(
      {
        "model_cfg": asdict(self.model.cfg),
        "prop_shape": self.model.motor.prop_shape,
        "num_actions": self.model.motor.num_actions,
        "motor_state_dict": self.model.motor.state_dict(),
      },
      self.log_dir / "motor.pt",
    )

  def load(self, path: Path) -> None:
    checkpoint = torch.load(path, map_location=self.device, weights_only=True)
    self.model.load_state_dict(checkpoint["model_state_dict"])
    self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    self.iteration = checkpoint["iteration"]
    self.num_samples = checkpoint["num_samples"]
    self._has_previous.zero_()
    self._episode_lengths.zero_()
    self._recent_episode_lengths.clear()
