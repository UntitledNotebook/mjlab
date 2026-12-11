"""Causal clip-diagonal forward filter for the staged localization diagnostic."""

import torch
from torch import nn
from torch.nn import functional as F

from .policy import HierarchicalHead


class BayesEmission(nn.Module):
  def __init__(self, seconds: int):
    super().__init__()
    self.seconds = seconds
    self.sensor = nn.Sequential(nn.Linear(93, 128), nn.ELU(), nn.Linear(128, 64))
    self.cells = nn.Embedding(9 * seconds, 64)
    self.bias = nn.Embedding(9 * seconds, 1)

  def fit_loss(
    self, x: torch.Tensor, indices: torch.Tensor, permutation: torch.Tensor
  ) -> torch.Tensor:
    cell = indices[:, 0] * self.seconds + indices[:, 1] // 50
    embedding = self.sensor(x)
    positive = (embedding * self.cells(cell)).sum(-1) + self.bias(cell).squeeze(-1)
    shuffled = cell[permutation]
    negative = (embedding * self.cells(shuffled)).sum(-1) + self.bias(shuffled).squeeze(
      -1
    )
    return (F.softplus(-positive).mean() + F.softplus(negative).mean()) / 2

  def initial(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
      "belief": x.new_zeros((x.shape[0], 9, self.seconds * 10)),
      "age": x.new_zeros((x.shape[0],), dtype=torch.long),
      "frame": x.new_zeros((x.shape[0],), dtype=torch.long),
      "clip": x.new_zeros((x.shape[0],), dtype=torch.long),
    }

  def step(
    self,
    sensor: torch.Tensor,
    hidden: torch.Tensor,
    head: HierarchicalHead,
    state: dict[str, torch.Tensor],
  ):
    age = state["age"]
    rows = (age % 5 == 0).nonzero().flatten()
    belief, frame, clip = state["belief"], state["frame"] + 1, state["clip"]
    if rows.numel():
      previous = belief[rows]
      tail = torch.logaddexp(previous[:, :, -2:-1], previous[:, :, -1:])
      transported = torch.cat(
        (torch.full_like(previous[:, :, :1], float("-inf")), previous[:, :, :-2], tail),
        -1,
      )
      prior = torch.where((age[rows] == 0)[:, None, None], previous, transported)
      likelihood = (
        F.linear(
          self.sensor(sensor[rows]), self.cells.weight, self.bias.weight.flatten()
        )
        .reshape(-1, 9, self.seconds)
        .repeat_interleave(10, dim=-1)
      )
      log_posterior = prior + likelihood / 2
      log_posterior -= log_posterior.flatten(1).logsumexp(-1)[:, None, None]
      belief = belief.index_copy(0, rows, log_posterior)
      mode = log_posterior.flatten(1).argmax(-1)
      winner, tick = mode // (self.seconds * 10), mode % (self.seconds * 10)
      local = head.frame_logits(hidden[rows], winner, tick // 10).argmax(-1)
      clip = clip.index_copy(0, rows, winner)
      frame = frame.index_copy(0, rows, 5 * tick + local % 5)
    frame = frame.clamp_max(self.seconds * 50 - 1)
    return (clip, frame.to(sensor.dtype)), {
      "belief": belief,
      "frame": frame,
      "clip": clip,
      "age": age + 1,
    }
