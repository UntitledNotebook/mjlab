"""Budgeted supervised phases before the strictly on-policy staged update."""

from enum import IntEnum

import torch
from tensordict import TensorDict
from torch.distributed import distributed_c10d as dist
from torch.nn import functional as F

from .policy import STAGED_WARMUP_STEPS, FrozenRolloutNormalizer
from .rl import (
  BlindActor,
  BlindAuxPPO,
  gradients,
  independent_seed,
  observation,
  rank_mean,
)


class TrainingPhase(IntEnum):
  CALIBRATION = 0
  MIXED_DAGGER = 1
  STUDENT_DAGGER = 2
  PPO = 3


def training_phase(iteration: int, total: int) -> TrainingPhase:
  fifth = total // 5
  if iteration < fifth:
    return TrainingPhase.CALIBRATION
  if iteration < 2 * fifth:
    return TrainingPhase.MIXED_DAGGER
  if iteration < 3 * fifth:
    return TrainingPhase.STUDENT_DAGGER
  return TrainingPhase.PPO


def oracle_probability(phase: TrainingPhase, iteration: int, total: int) -> float:
  if phase == TrainingPhase.CALIBRATION:
    return 1.0
  if phase == TrainingPhase.MIXED_DAGGER:
    fifth = total // 5
    # A one-update smoke phase still exercises teacher/student mixing.
    return 0.5 * (1 - (iteration - fifth) / max(1, fifth - 1))
  return 0.0


def rollout_action(
  alg: BlindAuxPPO,
  supervisor: "StagedTraining | BlindDagger | None",
  phase: TrainingPhase,
  obs: TensorDict,
  probability: float,
) -> torch.Tensor:
  if phase == TrainingPhase.PPO:
    return alg.act(obs)
  assert supervisor is not None
  return supervisor.collect_action(obs, probability)


def configure_staged_parameters(alg: BlindAuxPPO, phase: TrainingPhase) -> None:
  ppo = phase == TrainingPhase.PPO
  alg.core.experts.requires_grad_(False)
  alg.core.expert_projection.requires_grad_(False)
  alg.core.trunk.requires_grad_(ppo and alg.options.staged_trunk_lr_scale > 0)
  alg.core.residual.requires_grad_(phase != TrainingPhase.CALIBRATION)
  # Preserve the source controller's input transform along with its weights.
  alg.adapt_actor_normalizer = False


class EpisodeJitter:
  """Sample an asymmetric coordinate error only when an episode starts."""

  def __init__(self, size: int, device: torch.device, seed: int):
    self.rng = torch.Generator(device=device).manual_seed(seed)
    # In signed order -5 through +5. Positive errors are more common.
    self.weights = torch.tensor(
      [30, 30, 25, 35, 60, 550, 90, 50, 40, 45, 45],
      dtype=torch.float32,
      device=device,
    )
    self.offset = torch.empty(size, device=device, dtype=torch.long)
    self.reset(torch.ones_like(self.offset, dtype=torch.bool))

  def reset(self, dones: torch.Tensor) -> None:
    rows = dones.reshape(-1).nonzero().flatten()
    if rows.numel():
      self.offset[rows] = (
        torch.multinomial(
          self.weights, rows.numel(), replacement=True, generator=self.rng
        )
        - 5
      )

  def state_dict(self) -> dict:
    return {"rng": self.rng.get_state(), "offset": self.offset.cpu().clone()}

  def load_state_dict(self, state: dict) -> None:
    self.rng.set_state(state["rng"].cpu())
    self.offset.copy_(state["offset"])


class StagedTraining:
  """Supervised updates read only their own rollout, never a PPO rollout."""

  def __init__(
    self,
    alg: BlindAuxPPO,
    teacher: BlindActor,
    oracle: BlindActor | None,
    seed: int,
    phase_jitter: str = "none",
  ):
    self.alg = alg
    self.labeler = teacher if oracle is None else oracle
    storage = alg.storage.actions
    self.labels = torch.empty_like(storage)
    self.label_stats = FrozenRolloutNormalizer(29, epsilon=1e-4).to(storage.device)
    self.rng = torch.Generator(device=storage.device).manual_seed(seed)
    self.jitter = (
      EpisodeJitter(storage.size(1), storage.device, independent_seed(seed, 0, "phase"))
      if phase_jitter == "episode"
      else None
    )

  @torch.no_grad()
  def collect_action(self, obs: TensorDict, probability: float) -> torch.Tensor:
    self.alg.act(obs, self.jitter.offset if self.jitter else None)
    distribution_params = self.alg.transition.distribution_params
    assert distribution_params is not None
    student = distribution_params[0]
    target = self.labeler(obs)
    self.labels[self.alg.storage.step].copy_(target)
    self.label_stats.accumulate(target)
    if probability > 0:
      draw = torch.rand(
        (student.shape[0], 1), generator=self.rng, device=student.device
      )
      student = torch.where(draw < probability, target, student)
    self.alg.transition.actions = student
    return student

  def reset(self, dones: torch.Tensor) -> None:
    self.labeler.reset(dones)
    if self.jitter:
      self.jitter.reset(dones)

  def update(self, phase: TrainingPhase) -> dict[str, float]:
    alg = self.alg
    staged = alg.core.arm == "staged"
    localization_only = staged and phase == TrainingPhase.CALIBRATION
    warm_critic = staged and phase == TrainingPhase.STUDENT_DAGGER
    train_parameters = [p for p in alg.actor_parameters if p.requires_grad]
    imitation_parameters = (
      list(alg.core.residual.parameters()) if staged and not localization_only else []
    )
    imitation_ids = {id(p) for p in imitation_parameters}
    train_parameters = [p for p in train_parameters if id(p) not in imitation_ids]
    totals = []
    localization = self.labels.new_zeros(7, dtype=torch.float64)
    for epoch in range(alg.num_learning_epochs):
      for rows in alg.blocks():
        mean, h = alg.replay(rows, detach_residual=staged)
        imitation = mean.new_zeros(())
        if not localization_only:
          error = (mean - self.labels[:, rows]) / (self.label_stats.std + 1e-4)
          imitation = F.smooth_l1_loss(error, torch.zeros_like(error))
        auxiliary = alg.auxiliary(rows, h)
        weight = 1.0 if localization_only else alg.options.aux_weight
        if not localization_only and alg.options.aux_grad_cap:
          weight = alg.grad_weight(imitation, auxiliary)
        value_loss = imitation.new_zeros(())
        if warm_critic:
          value = alg.blind_critic(alg.data[:, rows])
          value_loss = F.mse_loss(value, alg.storage.returns[:, rows])
          alg._optimizer_step(alg.critic_optimizer, alg.value_parameters, value_loss)
        alg._optimizer_step(
          alg.actor_optimizer,
          train_parameters,
          imitation + weight * auxiliary,
          imitation_parameters,
        )
        totals.append(
          torch.stack((imitation.detach(), auxiliary.detach(), value_loss.detach()))
        )
        if staged and epoch == alg.num_learning_epochs - 1:
          with torch.no_grad():
            clip, frame, _, age = observation(alg.data, ("aux_targets", "indices"))[
              :, rows
            ].unbind(-1)
            correct = h.main_h[..., 512:521].argmax(-1) == clip
            error_frames = (h.main_h[..., 521] - frame).abs()
            early = age < STAGED_WARMUP_STEPS
            localization += torch.stack(
              (
                correct.sum(),
                error_frames.new_tensor(clip.numel()),
                error_frames.sum(),
                (error_frames * correct).sum(),
                (error_frames * early).sum(),
                early.sum(),
                (correct & early).sum(),
              )
            )
    diagnostics = alg.update_bayes()
    if staged:
      right, count, error, conditional, early_error, early_count, early_right = (
        rank_mean(localization).tolist()
      )
      diagnostics.update(
        clip_accuracy=right / count,
        phase_mae_frames=error / count,
        phase_mae_given_id_frames=conditional / max(right, 1),
        early_phase_mae_frames=early_error / max(early_count, 1),
        early_clip_accuracy=early_right / max(early_count, 1),
      )
    self.label_stats.commit()
    alg.commit()
    alg.storage.clear()
    alg.completed_updates += 1
    action, aux, value = torch.stack(totals).mean(0).tolist()
    if warm_critic:
      diagnostics["critic_warmup_loss"] = value
    return {"imitation": action, "aux": aux, **alg.last_grad_metrics, **diagnostics}


def blind_phase(
  iteration: int, total: int, residual: bool, graft: bool = False
) -> TrainingPhase:
  if graft:
    if iteration < round(total * 32 / 125):
      return TrainingPhase.CALIBRATION
    if iteration < round(total * 85 / 125):
      return TrainingPhase.STUDENT_DAGGER
    return TrainingPhase.PPO
  if iteration < total // 10:
    return TrainingPhase.CALIBRATION
  if not residual and iteration < total * 4 // 10:
    return TrainingPhase.MIXED_DAGGER
  if iteration < total * 9 // 10:
    return TrainingPhase.STUDENT_DAGGER
  return TrainingPhase.PPO


class BlindDagger:
  """Use only T0 labels. The embedded parent supplies residual calibration actions."""

  def __init__(
    self,
    alg: BlindAuxPPO,
    label_teacher: BlindActor,
    total: int,
    seed: int,
    controller_source: BlindActor | None = None,
  ):
    self.alg = alg
    self.residual = alg.core.arm == "reset-residual"
    self.graft = alg.core.graft is not None
    self.parent = controller_source
    self.total = total
    self.label_teacher = label_teacher
    self.behavior_teacher = None if self.residual or self.graft else label_teacher
    self.labels = torch.empty_like(alg.storage.actions)
    self.assisted = torch.zeros_like(self.labels[..., 0], dtype=torch.bool)
    self.mixing = torch.zeros_like(self.assisted[0])
    self.pending = torch.ones_like(self.mixing)
    self.rng = torch.Generator(device=self.labels.device).manual_seed(seed)
    self.label_stats = FrozenRolloutNormalizer(29, epsilon=1e-4).to(self.labels.device)
    self.margins = torch.empty(0)
    self._verify_roles(controller_source)

  @torch.no_grad()
  def _verify_roles(self, controller_source: BlindActor | None) -> None:
    if (
      self.label_teacher.core.arm != "t0"
      or self.label_teacher.core.full != self.alg.core.full
    ):
      raise ValueError("blind-dagger labels require a same-scope T0 teacher")
    if (self.residual or self.graft) != (controller_source is not None):
      raise ValueError("A residual or memory graft requires a controller source")
    raw = self.labels.new_full((2, 93), 0.1)
    geometry = raw.new_full((2, self.label_teacher.core.geometry_width), -0.2)
    sample = TensorDict({"actor": raw, "geometry": geometry}, batch_size=[2])
    label = self.label_teacher(sample)
    self.label_teacher.reset()
    t0 = self.label_teacher.core
    expected = t0.step(raw, t0.initial(raw), geometry)[0]
    if not torch.equal(label, expected):
      raise ValueError("Label teacher failed T0 mean-action parity")
    if controller_source is not None:
      source = controller_source.core
      if self.graft:
        self.alg.core.load_graft_parent(source)
        return
      if source.arm != "reset-moe" or source.full != self.alg.core.full:
        raise ValueError("Expected a frozen reset-moe controller")
      self.alg.core.load_reset_parent(source)
      # With true coordinates the reset controller executes its MoE-T1 exactly.
      last = source.scope_frames - 1
      coordinates = raw.new_tensor([[1, 20, last], [4, 127, last]])
      moe = source.step(raw, source.initial(raw), coordinates, "true-both")[0]
      if torch.equal(label, moe):
        raise ValueError("MoE controller must not supply blind-dagger labels")

  @torch.no_grad()
  def check_graft(self) -> float:
    """Prove exact G1 exit parity on fresh, carried and partially reset rows."""
    assert self.parent is not None
    parent = self.parent.core
    student = self.alg.core
    samples = observation(self.alg.data, "actor")[:12, :8]
    a, b = parent.initial(samples[0]), student.initial(samples[0])
    errors = []
    for step, x in enumerate(samples):
      base, _, _, a, _ = parent.step(x, a, x[:, :0])
      mean, _, _, b, _ = student.step(x, b, x[:, :0])
      errors.append((mean - base).abs().max())
      if step == 5:
        reset = torch.arange(len(x), device=x.device) % 2 == 0
        a, b = parent.reset_state(a, reset), student.reset_state(b, reset)
    error = float(torch.stack(errors).max())
    if error != 0:
      raise RuntimeError(f"G1 changed the frozen controller by {error}")
    return error

  def probability(self, iteration: int) -> float:
    if self.behavior_teacher is None:
      return 0.0
    start, end = self.total // 10, self.total * 4 // 10
    if iteration < start:
      return 1.0
    return 0.5 * max(0, end - 1 - iteration) / (end - 1 - start)

  def warm_critic(self) -> bool:
    return (
      self.residual or self.graft or self.alg.completed_updates >= self.total * 3 // 4
    )

  @torch.no_grad()
  def collect_action(self, obs: TensorDict, probability: float) -> torch.Tensor:
    alg = self.alg
    alg.act(obs)
    params = alg.transition.distribution_params
    assert params is not None
    student = params[0]
    target = self.label_teacher(obs)
    step = alg.storage.step
    self.labels[step].copy_(target)
    if self.behavior_teacher is not None:
      rows = self.pending.nonzero().flatten()
      if rows.numel():
        self.mixing[rows] = (
          torch.rand(rows.numel(), device=student.device, generator=self.rng)
          < probability
        )
      self.pending.zero_()
    self.assisted[step].copy_(self.mixing)
    action = torch.where(self.mixing[:, None], target, student)
    alg.transition.actions = action
    return action

  def reset(self, dones: torch.Tensor) -> None:
    self.label_teacher.reset(dones)
    self.pending.copy_(dones.reshape(-1))

  def restart(self) -> None:
    """A simulator-wide reset starts entirely new teacher and student histories."""
    self.label_teacher.reset()
    self.alg.blind_actor.reset()
    self.mixing.zero_()
    self.pending.fill_(True)

  def state_dict(self) -> dict:
    return {
      "rng": self.rng.get_state(),
      "mixing": self.mixing.cpu().clone(),
      "pending": self.pending.cpu().clone(),
      "margins": self.margins,
      "label_stats": {
        key: value.cpu().clone() for key, value in self.label_stats.state_dict().items()
      },
    }

  def load_state_dict(self, state: dict) -> None:
    self.rng.set_state(state["rng"].cpu())
    self.mixing.copy_(state["mixing"])
    self.pending.copy_(state["pending"])
    self.margins = state["margins"].cpu()
    self.label_stats.load_state_dict(state["label_stats"])

  def _calibrate(self) -> None:
    self.label_stats.accumulate(self.labels)
    self.label_stats.commit()
    if self.graft:
      self.alg.core.graft_scale.copy_(self.label_stats.std.clamp_min(0.05))
    if self.residual:
      alg = self.alg
      alg.core.residual_scale.copy_(self.label_stats.std.clamp_min(0.05))
      # Count each reset once, independent of episode length and rollout cuts.
      first = torch.cat(
        (~alg.rollout_state["seen"][None], alg.storage.dones[:-1, :, 0].bool())
      )
      starts = alg.reset_margin[first].cpu()
      parts = [starts] * alg.gpu_world_size
      if alg.is_multi_gpu:
        dist.all_gather_object(parts, starts)
      self.margins = torch.cat((self.margins, *parts))

  def update(self, phase: TrainingPhase) -> dict[str, float]:
    alg = self.alg
    calibration = phase == TrainingPhase.CALIBRATION
    if calibration:
      self._calibrate()
    scale = self.label_stats.std.clamp_min(0.05)
    threshold = float(self.margins.quantile(0.5)) if self.residual else 0.0
    train_actor = not (calibration and self.residual)
    memory_only = calibration and self.graft
    train_critic = self.warm_critic()
    values, losses = [], []
    gru_norm = 0.0
    epochs = 4 if memory_only else alg.num_learning_epochs
    for epoch in range(epochs):
      for mb, rows in enumerate(alg.blocks()):
        if train_critic:
          value = alg.blind_critic(alg.data[:, rows])
          critic_loss = F.mse_loss(value, alg.storage.returns[:, rows])
          alg._optimizer_step(alg.critic_optimizer, alg.value_parameters, critic_loss)
          values.append(critic_loss.detach())
        if not train_actor:
          continue
        mean, hidden = alg.replay(rows)
        error = (mean - self.labels[:, rows]) / scale
        imitation = F.smooth_l1_loss(error, torch.zeros_like(error))
        if (
          alg.core.memory_mode is None
          and epoch == epochs - 1
          and mb == alg.num_mini_batches - 1
        ):
          gru_norm = float(gradients(imitation, list(alg.core.gru.parameters())).norm())
        anchor = imitation.new_zeros(())
        if self.residual:
          delta = (mean - alg.parent_actions[:, rows]) / scale
          confident = alg.reset_margin[:, rows] >= threshold
          anchor = (delta.square().mean(-1) * confident).mean()
        aux = imitation.new_zeros(())
        weight = 0.0
        if alg.aux.arm == "phys-future" or alg.core.memory_mode is not None:
          aux = alg.auxiliary(rows, hidden)
          if not memory_only:
            weight = alg.grad_weight(imitation, aux)
        loss = aux if memory_only else imitation + 0.1 * anchor + weight * aux
        alg._optimizer_step(alg.actor_optimizer, alg.actor_parameters, loss)
        losses.append(torch.stack((imitation, anchor, aux)).detach())
    diagnostics = {}
    if alg.odom_optimizer is not None:
      diagnostics = alg.update_separate()
    alg.commit()
    alg.storage.clear()
    alg.completed_updates += 1
    metrics = {
      "teacher_fraction": float(rank_mean(self.assisted.float().mean())),
      "label_scale": float(scale.mean()),
      "gru_imitation_grad": gru_norm,
      "margin_threshold": threshold,
      **diagnostics,
      **alg.last_grad_metrics,
    }
    if losses:
      action, penalty, aux_loss = torch.stack(losses).mean(0).tolist()
      metrics.update(imitation=action, anchor=penalty, aux=aux_loss)
    if values:
      metrics["critic_warmup_loss"] = float(torch.stack(values).mean())
    return metrics
