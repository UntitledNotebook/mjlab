"""Budgeted supervised phases before the strictly on-policy staged update."""

from enum import IntEnum

import torch
from tensordict import TensorDict
from torch.nn import functional as F

from .policy import STAGED_WARMUP_STEPS, FrozenRolloutNormalizer
from .rl import BlindActor, BlindAuxPPO, independent_seed, observation, rank_mean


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
  supervisor: "StagedTraining | None",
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
            correct = h[..., 512:521].argmax(-1) == clip
            error_frames = (h[..., 521] - frame).abs()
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
