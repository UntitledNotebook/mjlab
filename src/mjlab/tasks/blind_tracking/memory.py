"""Dual-rate recurrent and Transformer-XL policies with replayable retention."""

import math
from typing import cast

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .odometry import Odometer, relative_pose

MemoryState = dict[str, torch.Tensor]
NO_EVICTION = 255
SCORE_DECAY = 2 ** (-1 / 250)


def select_rows(mask: torch.Tensor, new: torch.Tensor, old: torch.Tensor):
  mask = mask.reshape((-1,) + (1,) * (new.ndim - 1))
  return torch.where(mask, new, old)


class MemoryLayer(nn.Module):
  relative_freq: torch.Tensor
  recent_slots: torch.Tensor

  def __init__(self, selective: bool, odometry: bool, tag_dim: int):
    super().__init__()
    self.selective = selective
    self.odometry = odometry
    self.norm = nn.LayerNorm(128)
    self.qkv = nn.Linear(128, 384)
    self.out = nn.Linear(128, 128)
    self.ff = nn.Sequential(
      nn.LayerNorm(128), nn.Linear(128, 512), nn.ELU(), nn.Linear(512, 128)
    )
    if selective:
      self.novelty = nn.Linear(128, 1)
      self.age_weight = nn.Parameter(torch.zeros(4))
      self.register_buffer("recent_slots", torch.arange(64) < 20, persistent=False)
    if odometry:
      self.pose_keys = nn.Linear(tag_dim, 128, bias=False)
      self.pose_values = nn.Linear(tag_dim, 128, bias=False)
      nn.init.zeros_(self.pose_keys.weight)
      nn.init.zeros_(self.pose_values.weight)
    self.register_buffer("relative_freq", 10000 ** (-torch.arange(64) / 64))

  def forward(
    self,
    x: torch.Tensor,
    bank: torch.Tensor,
    valid: torch.Tensor,
    age: torch.Tensor,
    tags: torch.Tensor,
    intervention: str,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    qkv = self.qkv(self.norm(torch.cat((x[:, None], bank), dim=1)))
    q, k, v = qkv.reshape(x.shape[0], 65, 3, 4, 32).unbind(2)
    angle = age[..., None] * self.relative_freq
    relative = torch.cat((angle.sin(), angle.cos()), -1)
    if self.selective:
      relative = relative * self.recent_slots[None, :, None]
      if intervention == "recent-only":
        valid = valid & self.recent_slots
    k = torch.cat((k[:, :1], k[:, 1:] + relative.reshape(-1, 64, 4, 32)), 1)
    if self.odometry and intervention != "zero-odom":
      k = torch.cat(
        (k[:, :1], k[:, 1:] + self.pose_keys(tags).reshape(-1, 64, 4, 32)), 1
      )
      v = torch.cat(
        (v[:, :1], v[:, 1:] + self.pose_values(tags).reshape(-1, 64, 4, 32)), 1
      )
    logits = (q[:, :1] * k).sum(-1) / math.sqrt(32)
    if self.selective and intervention != "zero-age":
      log_age = age.clamp_min(1).log() - self.novelty(bank.detach()).squeeze(-1)
      older = ~self.recent_slots
      logits = torch.cat(
        (
          logits[:, :1],
          logits[:, 1:] + log_age[..., None] * self.age_weight * older[None, :, None],
        ),
        1,
      )
    logits = logits.masked_fill(
      ~F.pad(valid, (1, 0), value=True)[..., None], float("-inf")
    )
    weights = logits.softmax(dim=1)
    x = x + self.out((weights[..., None] * v).sum(dim=1).flatten(1))
    return x + self.ff(x), weights[:, 1:].mean(-1)


class SlowMemory(nn.Module):
  chunk_min_ages: torch.Tensor
  bank_indices: torch.Tensor
  spatial_freq: torch.Tensor

  def __init__(self, mode: str, coverage_slots: int = 0, tag_dim: int = 20):
    super().__init__()
    self.mode = mode
    self.selective = mode in ("selective", "odom")
    if coverage_slots and (not self.selective or not 0 < coverage_slots < 44):
      raise ValueError("Coverage requires 1–43 selective or odometry slots")
    self.coverage_slots = coverage_slots
    self.tag_dim = tag_dim
    self.chunk_encoder = nn.Sequential(nn.Linear(470, 128), nn.ELU())
    self.fast = nn.Sequential(nn.Linear(93, 128), nn.ELU())
    # Runtime constants follow the module device without adding checkpoint keys.
    self.register_buffer("chunk_min_ages", torch.arange(4, -1, -1), persistent=False)
    if mode == "dual":
      self.gru = nn.GRUCell(128, 287)
      self.readout = nn.Linear(287, 128)
    else:
      self.register_buffer("bank_indices", torch.arange(64), persistent=False)
      self.layers = nn.ModuleList(
        [MemoryLayer(self.selective, mode == "odom", tag_dim) for _ in range(2)]
      )
    if mode == "odom":
      self.odometer = Odometer()
      self.register_buffer(
        "spatial_freq",
        2 * math.pi / torch.tensor([1.0, 4.0, 16.0, 64.0]),
        persistent=False,
      )

  def pose_tags(self, pose: torch.Tensor, bank_pose: torch.Tensor) -> torch.Tensor:
    relative = relative_pose(pose.detach()[:, None], bank_pose.detach())
    xy, yaw = relative[..., :2], relative[..., 2:]
    if self.tag_dim == 4:  # Historical four-channel checkpoints.
      return torch.cat((xy, yaw.sin(), yaw.cos()), -1)
    radius = xy.norm(dim=-1, keepdim=True)
    bearing = xy / radius.clamp_min(1e-6) * torch.log1p(radius / 2).tanh()
    phase = (xy.unsqueeze(-1) * self.spatial_freq).flatten(-2)
    return torch.cat((bearing, yaw.sin(), yaw.cos(), phase.sin(), phase.cos()), -1)

  def _admit(self, scores, valid, slots_age, time):
    # Score updates include this read. Normalize only the comparison, so raw
    # attention mass follows a promoted token without changing its decay.
    mass = -torch.expm1(slots_age.clamp_min(1).float() * math.log(SCORE_DECAY))
    quality = (scores * (1 - SCORE_DECAY) / mass).masked_fill(~valid, -1.0)
    start = 20 + self.coverage_slots
    worst, index = quality[:, start:].min(dim=1)
    slot = torch.where(quality[:, 19] > worst, start + index, NO_EVICTION)
    if self.coverage_slots:
      periodic = 20 + (time // 20 - 1) % self.coverage_slots
      slot = torch.where(time % 20 == 0, periodic, slot)
    return torch.where(valid[:, 19], slot, NO_EVICTION).to(torch.uint8)

  def initial(self, x: torch.Tensor) -> MemoryState:
    b = x.shape[0]
    state = {
      "slow_age": x.new_zeros((b,), dtype=torch.long),
      "slow_chunk": x.new_zeros((b, 5, 93)),
      "slow_readout": x.new_zeros((b, 128)),
    }
    if self.mode == "dual":
      state["slow_gru"] = x.new_zeros((b, 287))
    else:
      state.update(
        bank=x.new_zeros((b, 64, 2, 128)),
        bank_ticks=x.new_zeros((b, 64), dtype=torch.long),
        bank_valid=x.new_zeros((b, 64), dtype=torch.bool),
        bank_scores=x.new_zeros((b, 64)),
        bank_pose=x.new_zeros((b, 64, 3)),
      )
    if self.mode == "odom":
      state.update(self.odometer.initial(x))
    return state

  def _tick(
    self,
    state: MemoryState,
    replay: torch.Tensor | None,
    intervention: str,
  ) -> tuple[MemoryState, torch.Tensor]:
    age = state["slow_age"]
    chunk = state["slow_chunk"]
    available = age[:, None] >= self.chunk_min_ages
    x = self.chunk_encoder(torch.cat((chunk.flatten(1), available.float()), -1))
    no_eviction = torch.full_like(age, NO_EVICTION, dtype=torch.uint8)
    if self.mode == "dual":
      h = self.gru(x, state["slow_gru"])
      return {"slow_gru": h, "slow_readout": self.readout(h)}, no_eviction

    bank = state["bank"]
    time = age // 5
    slots_age = time[:, None] - state["bank_ticks"]
    valid = state["bank_valid"]
    pose = (
      state["odom_pose"] if self.mode == "odom" else bank.new_zeros((x.shape[0], 3))
    )
    tags = self.pose_tags(pose, state["bank_pose"]) if self.mode == "odom" else pose
    token = [x]
    x, attention = self._attend(
      0, x, bank[:, :, 0], valid, slots_age, tags, intervention
    )
    token.append(x)
    x, _ = self._attend(1, x, bank[:, :, 1], valid, slots_age, tags, intervention)

    scores = (state["bank_scores"].detach() * SCORE_DECAY + attention.detach()) * valid
    recent = 20 if self.selective else 64
    slot = no_eviction
    if self.selective:
      if replay is None:
        slot = self._admit(scores, valid, slots_age, time)
      else:
        slot = replay
    replace = slot.long()[:, None] == self.bank_indices
    new = {"slow_readout": x}
    entries = {
      "bank": (bank, torch.stack(token, dim=1)),
      "bank_valid": (valid, torch.ones_like(age, dtype=torch.bool)),
      "bank_ticks": (state["bank_ticks"], time),
      "bank_scores": (scores, torch.zeros_like(time, dtype=x.dtype)),
      "bank_pose": (state["bank_pose"], pose.detach()),
    }
    for name, (old, first) in entries.items():
      old_slots = old[:, recent:]
      if self.selective:
        extra = (1,) * (old.ndim - 2)
        replace_old = replace[:, recent:].reshape((old.shape[0], 64 - recent) + extra)
        old_slots = torch.where(replace_old, old[:, recent - 1 : recent], old_slots)
      new[name] = torch.cat((first[:, None], old[:, : recent - 1], old_slots), dim=1)
    return new, slot

  def _attend(
    self,
    layer,
    x,
    bank,
    valid,
    age,
    tags,
    intervention,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    module = self.layers[layer]
    inputs = (x, bank, valid, age, tags, intervention)
    if torch.is_grad_enabled():
      # Long chronological blocks otherwise retain all K/V projections to
      # backpropagate through the active slow ticks.
      return cast(
        tuple[torch.Tensor, torch.Tensor],
        checkpoint(module, *inputs, use_reentrant=False, preserve_rng_state=False),
      )
    return module(*inputs)

  def replay_sequence(
    self,
    x: torch.Tensor,
    dones: torch.Tensor,
    state: MemoryState,
    evictions: torch.Tensor | None,
    odom_poses: torch.Tensor | None,
    intervention: str = "none",
  ) -> torch.Tensor:
    """Batch successive slow ticks across independent environment rows."""
    steps, batch = x.shape[:2]
    time = torch.arange(steps, device=x.device)[:, None]
    reset = F.pad(dones[:-1, :, 0].bool(), (0, 0, 1, 0))
    start = torch.where(reset, time, 0).cummax(0).values
    age = time - start + torch.where(start == 0, state["slow_age"], 0)
    ticks = age.remainder(5) == 0

    # Different environments can take their next slow tick together. Each
    # environment's own tick order, reset, and eviction are preserved.
    ordinal = ticks.cumsum(0) - 1
    t, env = ticks.nonzero(as_tuple=True)
    wave = ordinal[t, env]
    # Every row participates once in each complete wave. Keep environment
    # order there so index_copy backward need not retain a second whole bank.
    order = (wave * batch + env).argsort()
    t, env = t[order], env[order]
    sizes = wave.bincount().tolist()
    chunks = torch.cat((state["slow_chunk"].detach()[:, 1:].transpose(0, 1), x), dim=0)
    chunks = chunks.unfold(0, 5, 1).transpose(-1, -2)

    names = (
      ("slow_gru",)
      if self.mode == "dual"
      else (
        "bank",
        "bank_ticks",
        "bank_valid",
        "bank_scores",
        "bank_pose",
      )
    )
    # Stop credit at the segment boundary, not at every write inside it.
    persistent = {name: state[name].detach().clone() for name in names}
    initial = state["slow_readout"].detach()
    readouts = []
    for times, rows in zip(t.split(sizes), env.split(sizes), strict=True):
      complete = rows.numel() == batch
      reset_rows = reset[times, rows]
      tick_input = {}
      for name, value in persistent.items():
        previous = value if complete else value[rows]
        tick_input[name] = select_rows(reset_rows, torch.zeros_like(previous), previous)
      tick_age = age[times, rows]
      valid = tick_age[:, None] >= self.chunk_min_ages
      tick_input["slow_age"] = tick_age
      tick_input["slow_chunk"] = torch.where(valid[..., None], chunks[times, rows], 0.0)
      if self.mode == "odom":
        assert odom_poses is not None
        tick_input["odom_pose"] = odom_poses[times, rows].detach()
      slots = None if evictions is None else evictions[times, rows]
      updated, _ = self._tick(tick_input, slots, intervention)
      readouts.append(updated["slow_readout"])
      for name, value in persistent.items():
        if complete:
          persistent[name] = updated[name]
        elif name in ("bank", "slow_gru"):
          persistent[name] = value.index_copy(0, rows, updated[name])
        else:
          value.index_copy_(0, rows, updated[name])

    # A short block can end before the first tick in every row.
    if not readouts:
      return initial[None].expand(steps, -1, -1)
    table = x.new_zeros((steps * batch, 128)).index_copy_(
      0, t * batch + env, torch.cat(readouts)
    )
    table = torch.cat((initial, table), dim=0)
    latest = torch.where(ticks, time + 1, 0).cummax(0).values
    return table[latest * batch + torch.arange(batch, device=x.device)]

  def forward(
    self,
    x: torch.Tensor,
    raw: torch.Tensor,
    state: MemoryState,
    replay: torch.Tensor | None = None,
    intervention: str = "none",
    dense: bool = False,
  ) -> tuple[torch.Tensor, torch.Tensor, MemoryState, torch.Tensor]:
    state = dict(state)
    if self.mode == "odom":
      with torch.no_grad():
        _, odom_state = self.odometer(raw, state)
      state.update(odom_state)
    age = state["slow_age"]
    state["slow_chunk"] = torch.cat((state["slow_chunk"][:, 1:], x[:, None]), 1)
    update = age.remainder(5) == 0
    if dense:
      tick_state, slot = self._tick(state, replay, intervention)
      for name, value in tick_state.items():
        state[name] = select_rows(update, value, state[name])
      slot = torch.where(update, slot, NO_EVICTION)
    else:
      rows = update.nonzero().flatten()
      slot = torch.full_like(age, NO_EVICTION, dtype=torch.uint8)
      if rows.numel():
        tick_state, chosen = self._tick(
          {name: value[rows] for name, value in state.items()},
          None if replay is None else replay[rows],
          intervention,
        )
        for name, value in tick_state.items():
          state[name] = state[name].index_copy(0, rows, value)
        slot[rows] = chosen
    state["slow_age"] = age + 1
    return self.fast(x), state["slow_readout"], state, slot
