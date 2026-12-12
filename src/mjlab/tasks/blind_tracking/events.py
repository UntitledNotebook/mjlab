"""Training-only jump approaches and per-rank failure lead-ins."""

from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from mjlab.tasks.scaletrack.g1 import TRACKED_BODIES, robot_cfg
from mjlab.tasks.scaletrack.motion import MotionLibrary
from mjlab.utils.lab_api.math import matrix_from_quat

SOURCES = ("f0", "uniform", "event", "failure")
ENTRY_OFFSETS = (-35, 0, 30, 100)
CAPACITY = 512


@dataclass(frozen=True)
class Jump:
  clip: int
  peak: int
  high: bool
  chain_start: int


class JumpEntries:
  """Count decisions at each jump landmark, before failure or auto-reset."""

  def __init__(self, events: list[Jump], lengths: torch.Tensor):
    self.events = events
    offsets = len(ENTRY_OFFSETS)
    lookup = torch.zeros(len(lengths), int(lengths.max()), offsets, dtype=torch.long)
    for i, event in enumerate(events, 1):
      for j, lag in enumerate(ENTRY_OFFSETS):
        frame = event.peak + lag
        if 0 <= frame < lookup.size(1):
          lookup[event.clip, frame, j] = i
    self.lookup = lookup.to(lengths.device)

  def count(
    self, clip: torch.Tensor, frame: torch.Tensor, source: torch.Tensor
  ) -> torch.Tensor:
    # Keep coincident landmarks of nearby peaks separate. Only transfer sparse
    # hits to the histogram, avoiding atomic contention on non-event decisions.
    ids = self.lookup[clip.flatten(), frame.flatten()]
    row, lag = ids.nonzero(as_tuple=True)
    index = ((ids[row, lag] - 1) * len(SOURCES) + source.flatten()[row]) * len(
      ENTRY_OFFSETS
    ) + lag
    counts = ids.new_zeros(len(self.events), len(SOURCES), len(ENTRY_OFFSETS))
    counts.view(-1).scatter_add_(0, index, torch.ones_like(index))
    return counts

  def records(self, counts: torch.Tensor) -> list[dict]:
    return [
      dict(clip=event.clip, peak=event.peak, source=source, entries=entries)
      for event, groups in zip(self.events, counts.tolist(), strict=True)
      for source, entries in zip(SOURCES, groups, strict=True)
      if any(entries)
    ]


def find_jumps(library: MotionLibrary) -> list[Jump]:
  """Scan full takes in manifest order. argmax breaks ties toward the start."""
  z = library.data["body_pos_w"][:, 0, 2].cpu().numpy()
  events = []
  for clip, (start, length) in enumerate(
    zip(library.starts.tolist(), library.lengths.tolist(), strict=True)
  ):
    height = z[start : start + length]
    above = height > 1.15
    edges = np.flatnonzero(np.diff(above, prepend=False, append=False))
    previous = -80
    first = 0
    for left, right in edges.reshape(-1, 2):
      peak = int(left + height[left:right].argmax())
      if peak - previous >= 80:
        first = peak
      events.append(Jump(clip, peak, bool(height[peak] > 1.20), first))
      previous = peak
  return events


def grounded_frames(library: MotionLibrary) -> torch.Tensor:
  """Lowest endpoint minus radius of any nominal ankle collision capsule."""
  model = robot_cfg().build().compile()
  pos = library.data["body_pos_w"]
  quat = library.data["body_quat_w"]
  grounded = torch.zeros_like(pos[:, 0, 2], dtype=torch.bool)
  for side in ("left", "right"):
    name = f"{side}_ankle_roll_link"
    body = TRACKED_BODIES.index(name)
    ids = (model.geom_bodyid == model.body(name).id) & (
      model.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE
    )
    center = pos.new_tensor(model.geom_pos[ids])
    radius, half = pos.new_tensor(model.geom_size[ids, :2]).unbind(-1)
    axis = matrix_from_quat(pos.new_tensor(model.geom_quat[ids]))[:, :, 2]
    up = matrix_from_quat(quat[:, body])[:, 2, :]
    bottom = pos[:, body, 2:3] + up @ center.T - (up @ axis.T).abs() * half - radius
    grounded |= bottom.amin(dim=1) <= 0.05
  return grounded


class EventSampler:
  """Select a start within a previously sampled clip, without changing clip mass."""

  def __init__(self, library: MotionLibrary, seed: int):
    self.lengths = library.lengths
    device = self.lengths.device
    self.rng = torch.Generator(device=device).manual_seed(seed)
    self.ring = torch.zeros((9, CAPACITY), dtype=torch.int32, device=device)
    self.head = torch.zeros(9, dtype=torch.long, device=device)
    self.count = torch.zeros_like(self.head)
    self.sources = torch.zeros((2, 9, 4), dtype=torch.long, device=device)
    self.chain_draws = torch.zeros_like(self.head)

    grounded = grounded_frames(library).cpu().numpy()
    offsets = library.starts.tolist()
    lengths = self.lengths.tolist()
    events = find_jumps(library)
    # Index zero represents a missing event, realized as uniform RSI.
    groups = np.zeros((9, 2, len(events) + 1), dtype=np.int64)
    sizes = np.zeros((9, 2), dtype=np.int64)
    approaches = np.zeros((len(events) + 1, 66), dtype=np.int64)
    counts = np.zeros(len(events) + 1, dtype=np.int64)
    chains = np.zeros_like(counts)
    by_peak = {}
    for i, event in enumerate(events, 1):
      clip, peak = event.clip, event.peak
      by_peak[clip, peak] = i
      chains[i] = by_peak[clip, event.chain_start]
      legal = np.arange(max(0, peak - 100), min(lengths[clip] - 50, peak - 34))
      if not legal.size:
        continue
      frames = legal[grounded[offsets[clip] + legal]]
      if not frames.size:
        frames = legal
      approaches[i, : frames.size] = frames
      counts[i] = frames.size
      group = (clip, int(event.high))
      groups[clip, int(event.high), sizes[group]] = i
      sizes[group] += 1
    self.groups = torch.as_tensor(groups, device=device)
    self.sizes = torch.as_tensor(sizes, device=device)
    self.approaches = torch.as_tensor(approaches, device=device)
    self.counts = torch.as_tensor(counts, device=device)
    self.chains = torch.as_tensor(chains, device=device)

    # Precompute a slice of the sorted grounded frames for every possible
    # failure. The half-open right edge includes u_fail - 50.
    windows = np.zeros((9, max(lengths), 2), dtype=np.int64)
    ground = np.zeros((9, max(lengths)), dtype=np.int64)
    for clip, (offset, length) in enumerate(zip(offsets, lengths, strict=True)):
      frames = np.flatnonzero(grounded[offset : offset + length - 50])
      ground[clip, : frames.size] = frames
      fail = np.arange(length)
      left = frames.searchsorted(fail - 125)
      right = frames.searchsorted(fail - 49)
      windows[clip, :length, 0] = left
      windows[clip, :length, 1] = right - left
    self.windows = torch.as_tensor(windows, device=device)
    self.ground = torch.as_tensor(ground, device=device)

  def state_dict(self) -> dict:
    return {
      "rng": self.rng.get_state(),
      **{
        name: getattr(self, name).cpu().clone()
        for name in ("ring", "head", "count", "sources", "chain_draws")
      },
    }

  def load_state_dict(self, state: dict) -> None:
    self.rng.set_state(state["rng"].cpu())
    for name in ("ring", "head", "count", "sources", "chain_draws"):
      getattr(self, name).copy_(state[name])

  def record(self, clips: torch.Tensor, frames: torch.Tensor, failed: torch.Tensor):
    """Append in environment order, retaining the latest 512 even on overflow."""
    rows = failed.nonzero().flatten()
    if not rows.numel():
      return
    clip = clips[rows]
    hits = clip[:, None] == torch.arange(9, device=clip.device)
    total = hits.sum(0)
    ordinal = hits.cumsum(0).gather(1, clip[:, None]).flatten() - 1
    keep = ordinal >= total[clip] - CAPACITY
    slot = (self.head[clip] + ordinal) % CAPACITY
    self.ring[clip[keep], slot[keep]] = frames[rows[keep]].int()
    self.head.add_(total).remainder_(CAPACITY)
    self.count.add_(total).clamp_max_(CAPACITY)

  def sample(self, clips: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    frames, source = self.sample_with_source(clips)
    return frames, source != 0

  def sample_with_source(
    self, clips: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Return start frames and the realized source ID, including fallbacks."""
    draw, uniform, level, choice, chain, approach, entry, lead = torch.rand(
      (8, clips.numel()), device=clips.device, generator=self.rng
    )
    # Source IDs follow SOURCES. Choose the source before checking availability.
    requested = (draw >= 0.25).long() + (draw >= 0.625) + (draw >= 0.875)
    lower, high = self.sizes[clips].unbind(1)
    group = ((lower == 0) | ((level < 2 / 3) & (high > 0))).long()
    event = self.groups[clips, group, (choice * self.sizes[clips, group]).long()]
    first = self.chains[event]
    redirect = (chain < 0.5) & (first != event)
    event = torch.where(redirect, first, event)
    static = self.approaches[event, (approach * self.counts[event]).long()]

    size = self.count[clips]
    failure = self.ring[clips, (entry * size).long()].long()
    left, length = self.windows[clips, failure].unbind(1)
    dynamic = self.ground[clips, left + (lead * length).long()]
    fallback = ((requested == 2) & (self.counts[event] == 0)) | (
      (requested == 3) & ((size == 0) | (length == 0))
    )
    source = torch.where(fallback, 1, requested)
    for counts, index in zip(self.sources, (requested, source), strict=True):
      counts.view(-1).scatter_add_(0, clips * 4 + index, torch.ones_like(index))
    self.chain_draws.scatter_add_(0, clips, ((source == 2) & redirect).long())
    frame = (uniform * (self.lengths[clips] - 50)).long()
    frame = torch.where(source == 2, static, frame)
    frame = torch.where(source == 3, dynamic, frame)
    return torch.where(source == 0, 0, frame), source
