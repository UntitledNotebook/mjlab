"""Budgeted supervised phases before the strictly on-policy staged update."""

from enum import IntEnum

import torch
from tensordict import TensorDict
from torch.nn import functional as F

from .policy import FrozenRolloutNormalizer
from .rl import BlindActor, BlindAuxPPO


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
    calibration = phase == TrainingPhase.CALIBRATION
    frozen = (
      {id(p) for p in alg.core.experts.parameters()}
      if alg.core.arm == "staged" and not calibration
      else set()
    )
    train_parameters = [p for p in alg.actor_parameters if id(p) not in frozen]
    totals = []
    for _ in range(alg.num_learning_epochs):
      for rows in alg.blocks():
        mean, h = alg.replay(rows, calibration=calibration)
        error = (mean - self.labels[:, rows]) / (self.label_stats.std + 1e-4)
        imitation = F.smooth_l1_loss(error, torch.zeros_like(error))
        auxiliary = alg.auxiliary(rows, h)
        weight = (
          alg.grad_weight(imitation, auxiliary, 0.25)
          if phase == TrainingPhase.STUDENT_DAGGER
          else alg.options.aux_weight
        )
        alg._optimizer_step(
          alg.optimizer, train_parameters, imitation + weight * auxiliary
        )
        totals.append(torch.stack((imitation.detach(), auxiliary.detach())))
    self.label_stats.commit()
    alg.commit()
    alg.storage.clear()
    alg.completed_updates += 1
    action, aux = torch.stack(totals).mean(0).tolist()
    return {"imitation": action, "aux": aux}
