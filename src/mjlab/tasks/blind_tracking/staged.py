"""Budgeted supervised phases before the strictly on-policy staged update."""

from enum import IntEnum
from itertools import chain

import torch
from tensordict import TensorDict
from torch.nn import functional as F

from .policy import STAGED_WARMUP_STEPS, FrozenRolloutNormalizer
from .rl import BlindActor, BlindAuxPPO, observation, rank_mean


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
  cal = phase == TrainingPhase.CALIBRATION
  ppo = phase == TrainingPhase.PPO
  alg.core.experts.requires_grad_(cal)
  alg.core.expert_projection.requires_grad_(cal)
  alg.core.trunk.requires_grad_(cal or (ppo and alg.options.staged_trunk_lr_scale > 0))
  alg.core.residual.requires_grad_(not cal)
  # The calibrated controller consumes these same normalized features in DAgger.
  alg.adapt_actor_normalizer = cal


class StagedTraining:
  """Supervised updates read only their own rollout, never a PPO rollout."""

  def __init__(
    self, alg: BlindAuxPPO, teacher: BlindActor, oracle: BlindActor | None, seed: int
  ):
    self.alg = alg
    self.teacher = teacher
    self.oracle = oracle
    storage = alg.storage.actions
    self.labels = torch.empty_like(storage)
    self.label_stats = FrozenRolloutNormalizer(29, epsilon=1e-4).to(storage.device)
    self.rng = torch.Generator(device=storage.device).manual_seed(seed)

  @torch.no_grad()
  def collect_action(self, obs: TensorDict, probability: float) -> torch.Tensor:
    self.alg.act(obs)
    distribution_params = self.alg.transition.distribution_params
    assert distribution_params is not None
    student = distribution_params[0]
    target = self.teacher(obs)
    self.labels[self.alg.storage.step].copy_(target)
    self.label_stats.accumulate(target)
    if probability > 0:
      control = target if self.oracle is None else self.oracle(obs)
      draw = torch.rand(
        (student.shape[0], 1), generator=self.rng, device=student.device
      )
      student = torch.where(draw < probability, control, student)
    self.alg.transition.actions = student
    return student

  def reset(self, dones: torch.Tensor) -> None:
    self.teacher.reset(dones)
    if self.oracle is not None:
      self.oracle.reset(dones)

  def update(self, phase: TrainingPhase) -> dict[str, float]:
    alg = self.alg
    staged = alg.core.arm == "staged"
    calibration = phase == TrainingPhase.CALIBRATION
    warm_critic = staged and phase == TrainingPhase.STUDENT_DAGGER
    train_parameters = [p for p in alg.actor_parameters if p.requires_grad]
    imitation_parameters = []
    if staged:
      core = alg.core
      modules = (
        (core.experts, core.expert_projection, core.trunk)
        if calibration
        else (core.residual,)
      )
      imitation_parameters = list(chain.from_iterable(m.parameters() for m in modules))
      imitation_ids = {id(p) for p in imitation_parameters}
      train_parameters = [p for p in train_parameters if id(p) not in imitation_ids]
    totals = []
    localization = self.labels.new_zeros(7, dtype=torch.float64)
    for epoch in range(alg.num_learning_epochs):
      for rows in alg.blocks():
        mean, h = alg.replay(
          rows, calibration=calibration, detach_residual=staged and not calibration
        )
        error = (mean - self.labels[:, rows]) / (self.label_stats.std + 1e-4)
        imitation = F.smooth_l1_loss(error, torch.zeros_like(error))
        auxiliary = alg.auxiliary(rows, h)
        weight = 1.0 if staged else alg.options.aux_weight
        value_loss = imitation.new_zeros(())
        if warm_critic:
          value = alg.blind_critic(alg.data[:, rows])
          value_loss = F.mse_loss(value, alg.storage.returns[:, rows])
        alg._optimizer_step(
          alg.optimizer,
          train_parameters,
          imitation + weight * auxiliary + value_loss,
          imitation_parameters,
          alg.value_parameters if warm_critic else (),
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
    return {"imitation": action, "aux": aux, **diagnostics}
