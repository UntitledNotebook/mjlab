"""Nine-clip controllers and the proprioception-only deployment interface."""

from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.distributed import distributed_c10d as dist
from torch.nn import functional as F

from .mdp import T0_PREVIEWS, fourier
from .memory import NO_EVICTION, MemoryState, SlowMemory, select_rows

ARMS = (
  "t0",
  "spec-t1",
  "known-clip",
  "blind",
  "clip-head",
  "phase-head",
  "clip-phase",
  "future-pose",
  "explicit",
  "hybrid",
  "physical",
  "future",
  "phys-future",
  "detached",
  "t0-latent",
  "hier-time",
  "dynamics",
  "moe-t1",
  "reset-moe",
  "reset-residual",
  "staged",
  "mem-dual",
  "mem-fifo",
  "mem-selective",
  "mem-odom",
)
ORACLES = ("t0", "spec-t1", "known-clip", "moe-t1")
DETACHED = ("detached", "t0-latent")
RESET_ARMS = ("reset-moe", "reset-residual")
MOE_ARMS = ("moe-t1", *RESET_ARMS, "staged")
HISTORY = ("t0", "spec-t1", "explicit", "hybrid", *MOE_ARMS, *DETACHED)
STAGED_WARMUP_STEPS = 25
STAGED_STATE_KEYS = (
  "belief",
  "frame",
  "calls",
  "phase_candidate",
  "phase_candidate_clip",
  "phase_evidence",
)


class FrozenRolloutNormalizer(nn.Module):
  """Accumulate raw moments separately from the statistics used by the policy."""

  mean: torch.Tensor
  std: torch.Tensor
  moments: torch.Tensor
  count: torch.Tensor
  pending: torch.Tensor

  def __init__(self, width: int, epsilon: float = 0.01):
    super().__init__()
    self.epsilon = epsilon
    self.register_buffer("mean", torch.zeros(width))
    self.register_buffer("std", torch.ones(width))
    self.register_buffer("moments", torch.zeros(2, width, dtype=torch.float64))
    self.register_buffer("count", torch.zeros((), dtype=torch.float64))
    self.register_buffer(
      "pending", torch.zeros(2 * width + 1, dtype=torch.float64), persistent=False
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return (x - self.mean) / (self.std + self.epsilon)

  @torch.no_grad()
  def accumulate(self, x: torch.Tensor) -> None:
    data = x.reshape(-1, self.mean.numel()).double()
    self.pending[:-1].view_as(self.moments).add_(
      torch.stack((data.sum(0), data.square().sum(0)))
    )
    self.pending[-1] += data.shape[0]

  @torch.no_grad()
  def commit(self) -> None:
    if dist.is_initialized():
      dist.all_reduce(self.pending)
    count = self.pending[-1]
    sums, squares = self.pending[:-1].view_as(self.moments)
    n = self.count + count
    batch_mean = sums / count.clamp_min(1)
    batch_m2 = (squares - sums * batch_mean).clamp_min(0)
    mean, m2 = self.moments.unbind(0)
    delta = batch_mean - mean
    updated_mean = mean + delta * count / n.clamp_min(1)
    updated_m2 = m2 + batch_m2 + delta.square() * self.count * count / n.clamp_min(1)
    self.moments.copy_(torch.stack((updated_mean, updated_m2)))
    self.count.copy_(n)
    self.mean.copy_(updated_mean)
    std = (updated_m2 / n.clamp_min(1)).sqrt()
    self.std.copy_(torch.where(n > 0, std, self.std))
    self.pending.zero_()


def mlp(input_dim: int, output_dim: int) -> nn.Sequential:
  return nn.Sequential(
    nn.Linear(input_dim, 512),
    nn.ELU(),
    nn.Linear(512, 512),
    nn.ELU(),
    nn.Linear(512, 256),
    nn.ELU(),
    nn.Linear(256, output_dim),
  )


def hard_mode(logits: torch.Tensor) -> torch.Tensor:
  p = logits.softmax(-1)
  hard = F.one_hot(logits.argmax(-1), logits.shape[-1]).to(p.dtype)
  return hard + (p - p.detach())


class CoordinateHead(nn.Module):
  bins: torch.Tensor

  def __init__(self):
    super().__init__()
    self.clip = nn.Linear(512, 9)
    self.phase = nn.Linear(512, 512)
    self.register_buffer("bins", torch.arange(256))

  def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    clip = hard_mode(self.clip(h))
    logit, offsets = self.phase(h).chunk(2, dim=-1)
    phase = (hard_mode(logit) * (self.bins + offsets.sigmoid())).sum(-1, keepdim=True)
    return clip, phase / 256


class HierarchicalHead(nn.Module):
  def __init__(self, seconds: int, *, nonlinear: bool = True):
    super().__init__()
    self.nonlinear = nonlinear
    self.clip = nn.Linear(512, 9)
    self.seconds = nn.Linear(512, seconds)
    self.frames = nn.Linear(512, 50)
    self.clip_context = nn.Embedding(9, 512)
    self.second_context = nn.Embedding(seconds, 512)
    if nonlinear:
      self.clip_proj = nn.Linear(512, 512)
      self.sec_proj = nn.Linear(512, 512)
      self.second_norm = nn.LayerNorm(512)
      self.frame_norm = nn.LayerNorm(512)

  def _clip_features(self, h: torch.Tensor, clip: torch.Tensor) -> torch.Tensor:
    if self.nonlinear:
      return F.elu(self.second_norm(self.clip_proj(h) + self.clip_context(clip)))
    return h + self.clip_context(clip)

  def second_logits(self, h: torch.Tensor, clip: torch.Tensor) -> torch.Tensor:
    return self.seconds(self._clip_features(h, clip))

  def frame_logits(
    self, h: torch.Tensor, clip: torch.Tensor, seconds: torch.Tensor
  ) -> torch.Tensor:
    features = self._clip_features(h, clip)
    context = self.second_context(seconds)
    if self.nonlinear:
      return self.frames(F.elu(self.frame_norm(self.sec_proj(features) + context)))
    return self.frames(features + context)

  def phase_mode(
    self, h: torch.Tensor, clip: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    # Compare joint scores across plausible seconds. A marginal winner can
    # spread its mass across frames while a neighboring second has one clear mode.
    logits = self.second_logits(h, clip).log_softmax(-1)
    second_score, seconds = logits.topk(min(4, self.seconds.out_features), dim=-1)
    frames = self.frame_logits(h.unsqueeze(-2), clip.unsqueeze(-1), seconds)
    frame_score, frame = frames.log_softmax(-1).max(-1)
    score, mode = (second_score + frame_score).max(-1, keepdim=True)
    absolute = (50 * seconds + frame).gather(-1, mode).squeeze(-1)
    return absolute, score.squeeze(-1).exp()

  def decode(self, h: torch.Tensor, clip: torch.Tensor) -> torch.Tensor:
    return self.phase_mode(h, clip)[0]


class ClipExperts(nn.Module):
  """One stacked parameter per layer, with fixed top-1 routing."""

  frequencies: torch.Tensor

  def __init__(self, full: bool):
    super().__init__()
    count, exponent = (128, 12) if full else (32, 8)
    self.register_buffer("frequencies", 2.0 ** torch.linspace(0, exponent, count))
    self.weights = nn.ParameterList()
    self.biases = nn.ParameterList()
    for width, out in ((2 * count + 1, 512), (512, 512), (512, 256)):
      bound = width**-0.5
      self.weights.append(
        nn.Parameter(torch.empty(9, out, width).uniform_(-bound, bound))
      )
      self.biases.append(nn.Parameter(torch.empty(9, out).uniform_(-bound, bound)))

  def forward(self, clips: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    x = fourier(phase, self.frequencies).flatten(0, -2)
    flat = clips.flatten()
    output = x.new_zeros((flat.numel(), 256))
    for clip in range(9):
      rows = (flat == clip).nonzero().flatten()
      embedding = x.index_select(0, rows)
      for layer, (weight, bias) in enumerate(
        zip(self.weights, self.biases, strict=True)
      ):
        embedding = F.linear(embedding, weight[clip], bias[clip])
        if layer < 2:
          embedding = F.elu(embedding)
      output = output.index_copy(0, rows, embedding)
    return output.reshape(phase.shape[:-1] + (256,))


class ResetEstimator(nn.Module):
  """Infer the first clip and frame from joints, then count actor calls."""

  __constants__ = ["refine"]
  mean: torch.Tensor
  scale: torch.Tensor
  bin_offsets: torch.Tensor
  ridge: torch.Tensor

  def __init__(self, scope_frames: int, reset_refine: str = "none"):
    super().__init__()
    self.scope_frames = scope_frames
    self.spacing = 16
    self.bins = scope_frames // self.spacing + 2
    self.refine = reset_refine == "bin-ridge"
    if self.refine:
      self.register_buffer("ridge", torch.zeros(9 * self.bins, 59))
    self.register_buffer("mean", torch.zeros(58))
    self.register_buffer("scale", torch.ones(58))
    self.register_buffer(
      "bin_offsets", torch.tensor([-1, 0, 1], dtype=torch.long), persistent=False
    )
    self.net = nn.Sequential(
      nn.Linear(58, 512),
      nn.LayerNorm(512),
      nn.ELU(),
      nn.Linear(512, 512),
      nn.LayerNorm(512),
      nn.ELU(),
      nn.Linear(512, 512),
      nn.LayerNorm(512),
      nn.ELU(),
      nn.Linear(512, 9 * self.bins),
    )

  def _scores(self, x93: torch.Tensor):
    x = torch.cat((x93[:, 6:35], 4.0 * x93[:, 35:64]), 1)
    logits = self.net((x - self.mean) / self.scale)
    best = logits.argmax(1)
    clip = best // self.bins
    bins = (best % self.bins)[:, None] + self.bin_offsets
    # Gather only the three neighbors, never wrapping into another clip.
    indices = clip[:, None] * self.bins + bins.clamp(0, self.bins - 1)
    values = logits.gather(1, indices)
    values = values.masked_fill((bins < 0) | (bins >= self.bins), -torch.inf)
    weights = values.softmax(1)
    frame = self.spacing * (weights * bins).sum(1)
    # Preserve ties-to-even. The CUDA TorchScript fuser rounds half frames up.
    frame_id = frame.round_().long().clamp(0, self.scope_frames - 1)
    if self.refine:
      # Index by joint clip/bin, using the raw (unstandardized) sensor features.
      coeff = self.ridge.index_select(0, best)
      delta = ((coeff[:, :58] * x).sum(1) + coeff[:, 58]).clamp(-12.0, 12.0)
      delta.round_()
      local = best % self.bins
      refined = (self.spacing * local + delta.long()).clamp(0, self.scope_frames - 1)
      frame_id = torch.where(local == 0, frame_id, refined)
    return clip, frame_id, weights, logits

  def decode(self, x93: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    clip, frame, _, _ = self._scores(x93)
    return clip, frame

  @torch.jit.export
  def with_confidence(
    self,
    raw: torch.Tensor,
    first: torch.Tensor,
    clip: torch.Tensor,
    frame: torch.Tensor,
    conf: torch.Tensor,
    margin: torch.Tensor,
  ):
    frame = (frame + 1).clamp(0, self.scope_frames - 1)
    rows = first.nonzero().flatten()
    if rows.numel() > 0:
      new_clip, new_frame, weights, logits = self._scores(raw.index_select(0, rows))
      top = logits.topk(2, dim=1).values
      gap = top[:, 0] - top[:, 1]
      entropy = -(weights * weights.clamp_min(1e-8).log()).sum(1)
      # Spread in local bins. Center before squaring, including at the boundaries.
      center = (weights * self.bin_offsets).sum(1, keepdim=True)
      spread = (weights * (self.bin_offsets - center).square()).sum(1).sqrt()
      bounded = (gap * 0.2).contiguous().tanh()
      features = torch.stack((bounded, entropy, spread), dim=1)
      conf = conf.index_copy(0, rows, features)
      margin = margin.index_copy(0, rows, gap[:, None])
      clip = clip.index_copy(0, rows, new_clip)
      frame = frame.index_copy(0, rows, new_frame)
    return clip, frame, conf, margin

  def forward(
    self,
    raw: torch.Tensor,
    first: torch.Tensor,
    clip: torch.Tensor,
    frame: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    frame = (frame + 1).clamp(0, self.scope_frames - 1)
    rows = first.nonzero().flatten()
    if rows.numel() > 0:
      new_clip, new_frame = self.decode(raw.index_select(0, rows))
      clip = clip.index_copy(0, rows, new_clip)
      frame = frame.index_copy(0, rows, new_frame)
    return clip, frame


@torch.jit.script
def _gru_cell(
  x: torch.Tensor,
  h: torch.Tensor,
  wi: torch.Tensor,
  wh: torch.Tensor,
  bi: torch.Tensor,
  bh: torch.Tensor,
) -> torch.Tensor:
  # Scripting retains the backend-specific cell instead of tracing CPU gates.
  return torch.gru_cell(x, h, wi, wh, bi, bh)


class PolicyCore(nn.Module):
  frequencies: torch.Tensor
  residual_scale: torch.Tensor
  graft_scale: torch.Tensor
  projection: torch.Tensor

  def __init__(
    self,
    arm: str,
    full: bool,
    *,
    include_nav: bool = False,
    detach_explicit: bool = False,
    graft: str | None = None,
    hierarchy_nonlinear: bool = True,
    t0_preview: str = "none",
    memory_coverage_slots: int = 0,
    pose_tag_dim: int = 20,
    reset_refine: str = "none",
  ):
    super().__init__()
    if t0_preview != "none" and (arm != "t0" or t0_preview not in T0_PREVIEWS):
      raise ValueError("Extended preview requires a T0 controller")
    self.t0_preview = t0_preview
    self.arm = arm
    self.full = full
    self.graft = graft
    self.include_nav = include_nav
    self.detach_explicit = detach_explicit
    self.scope_frames = 25000 if full else 1500
    self.seconds = self.scope_frames // 50
    self.has_history = arm in HISTORY
    self.recurrent = arm not in (
      "t0",
      "spec-t1",
      "moe-t1",
      "reset-moe",
    ) and not arm.startswith("mem-")
    self.memory_mode = arm.removeprefix("mem-") if arm.startswith("mem-") else graft
    self.normalizer = FrozenRolloutNormalizer(93)
    self.register_buffer("frequencies", 2.0 ** torch.arange(11 if full else 8))
    if arm in RESET_ARMS:
      self.reset_estimator = ResetEstimator(self.scope_frames, reset_refine)
    elif self.recurrent:
      self.gru = nn.GRU(93, 512)
    width = 279 if self.has_history else 93
    if arm == "t0":
      self.geometry_normalizer = FrozenRolloutNormalizer(1260)
      self.geometry_width = 1260 + 252 * len(T0_PREVIEWS[t0_preview])
      width += 1260
    elif arm in ("spec-t1", "explicit", "hybrid"):
      width += 10 + 2 * self.frequencies.numel()
    elif arm == "known-clip":
      width += 512 + 9
    elif arm in DETACHED:
      self.estimator_normalizer = FrozenRolloutNormalizer(93)
      self.estimate_physical = nn.Linear(512, 45)
      prediction_width = 256 if arm == "t0-latent" else 5 * (40 if include_nav else 36)
      self.estimate_future = nn.Linear(512, prediction_width)
      projection = torch.empty(128, 45 + prediction_width)
      nn.init.orthogonal_(projection)
      self.register_buffer("projection", projection)
      width += 128
    elif arm.startswith("mem-"):
      width = 256
    elif arm in MOE_ARMS:
      self.experts = ClipExperts(full)
    else:
      width += 512
    self.trunk = mlp(width, 29)
    if t0_preview != "none":
      self.preview_projection = nn.Linear(504, 1024, bias=False)
      nn.init.zeros_(self.preview_projection.weight)
    if arm in MOE_ARMS:
      self.expert_projection = nn.Linear(256, 512, bias=False)
    if arm in RESET_ARMS:
      self.requires_grad_(False)
    if arm == "reset-residual":
      self.input_encoder = nn.Sequential(
        nn.Linear(93, 256), nn.LayerNorm(256), nn.SiLU()
      )
      self.gru = nn.GRU(256, 512)
      self.residual_head = nn.Sequential(
        nn.Linear(512 + 279 + 3, 256), nn.ELU(), nn.Linear(256, 29)
      )
      nn.init.zeros_(self.residual_head[2].get_parameter("weight"))
      nn.init.zeros_(self.residual_head[2].get_parameter("bias"))
      self.register_buffer("residual_scale", torch.ones(29))
    if arm in ("explicit", "hybrid"):
      self.coordinates = CoordinateHead()
    if arm in ("hybrid", "staged"):
      self.residual = nn.Linear(512, 512, bias=False)
      nn.init.zeros_(self.residual.weight)
    if arm == "staged":
      self.hierarchy = HierarchicalHead(self.seconds, nonlinear=hierarchy_nonlinear)
      self.belief_update = nn.Linear(512, 9, bias=False)
      self.pace_gate = nn.Linear(512, 1)
      nn.init.zeros_(self.belief_update.weight)
      nn.init.zeros_(self.pace_gate.weight)
      nn.init.constant_(self.pace_gate.bias, -4)
    if graft is not None:
      self.requires_grad_(False)
      self.graft_projection = nn.Linear(128 + 93, 29, bias=False)
      nn.init.zeros_(self.graft_projection.weight)
      self.register_buffer("graft_scale", torch.ones(29))
    if self.memory_mode is not None:
      self.memory = SlowMemory(self.memory_mode, memory_coverage_slots, pose_tag_dim)
      if graft is not None:
        self.memory.fast.requires_grad_(False)

  def load_graft_parent(self, source: "PolicyCore") -> None:
    if (source.arm, source.full, source.graft) != (self.arm, self.full, None):
      raise ValueError("Graft requires a matching ungrafted controller")
    # Strictly load every parent tensor, including normalization buffers.
    inherited = source.state_dict()
    additions = {
      key: value
      for key, value in self.state_dict().items()
      if key.startswith(("memory.", "graft_projection.")) or key == "graft_scale"
    }
    self.load_state_dict({**inherited, **additions}, strict=True)

  def motor_graft(self, slow: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return self.graft_scale * self.graft_projection(torch.cat((slow, x), -1)).tanh()

  def load_moe_controller(self, source: "PolicyCore") -> None:
    for name in ("experts", "expert_projection", "trunk", "normalizer"):
      getattr(self, name).load_state_dict(getattr(source, name).state_dict())

  def load_reset_parent(self, parent: "PolicyCore") -> None:
    self.load_moe_controller(parent)
    self.reset_estimator.load_state_dict(parent.reset_estimator.state_dict())

  def residual_cell(self, encoded: torch.Tensor, hidden: torch.Tensor):
    # cuDNN's single-step GRU can use reduced precision even in FP32 mode.
    # Use the same GRU weights and cell operation for export and replay.
    return _gru_cell(
      encoded,
      hidden,
      self.gru.get_parameter("weight_ih_l0"),
      self.gru.get_parameter("weight_hh_l0"),
      self.gru.get_parameter("bias_ih_l0"),
      self.gru.get_parameter("bias_hh_l0"),
    )

  def motor_residual(self, h: torch.Tensor, prop: torch.Tensor, conf: torch.Tensor):
    logits = self.residual_head(torch.cat((h, prop, conf), dim=-1))
    return (self.residual_scale * logits.tanh().contiguous()).contiguous()

  def initial(self, x: torch.Tensor) -> MemoryState:
    b = x.shape[0]
    state = {}
    if self.has_history:
      state.update(
        history=x.new_zeros((b, 2, 93)), seen=x.new_zeros((b,), dtype=torch.bool)
      )
    if self.recurrent:
      state["h"] = x.new_zeros((b, 512))
    if self.arm == "reset-residual":
      state.update(reset_conf=x.new_zeros((b, 3)), reset_margin=x.new_zeros((b, 1)))
    if self.arm in RESET_ARMS:
      state.update(
        clip=x.new_zeros((b,), dtype=torch.long),
        frame=x.new_zeros((b,), dtype=torch.long),
      )
    if self.arm == "staged":
      state.update(
        belief=x.new_zeros((b, 9)),
        frame=x.new_zeros((b,)),
        calls=x.new_zeros((b,), dtype=torch.long),
        phase_candidate=x.new_zeros((b,)),
        phase_candidate_clip=x.new_zeros((b,), dtype=torch.long),
        phase_evidence=x.new_zeros((b,), dtype=torch.long),
      )
    if self.memory_mode is not None:
      state.update(self.memory.initial(x))
    if self.graft and self.arm == "staged":
      state["route_clip"] = x.new_zeros((b,), dtype=torch.long)
    if not state:
      state["empty"] = x.new_zeros((b, 0))
    return state

  def reset_state(self, state: MemoryState, dones: torch.Tensor) -> MemoryState:
    return {
      key: select_rows(dones.reshape(-1).bool(), torch.zeros_like(value), value)
      for key, value in state.items()
    }

  def estimator_outputs(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return self.estimate_physical(h), self.estimate_future(h)

  def _staged_coordinates(
    self,
    h: torch.Tensor,
    state: MemoryState,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    calls = state["calls"]
    logits = self.hierarchy.clip(h)
    count = (calls + 1).clamp(max=10).unsqueeze(-1)
    state["belief"] = torch.where(
      (calls < 10)[:, None],
      state["belief"] + (logits - state["belief"]) / count,
      state["belief"],
    )
    belief = state["belief"] + 2 * self.belief_update(h).tanh()
    clip = belief.argmax(-1)
    observed_frame, confidence = self.hierarchy.phase_mode(h, clip)
    observed = observed_frame.to(h.dtype)
    predicted = state["frame"] + 1
    error = observed - predicted
    correction = (
      (error.abs() <= 8)
      * self.pace_gate(h).squeeze(-1).sigmoid()
      * error.clamp(-0.25, 0.25)
    )
    consistent = (
      ((observed - state["phase_candidate"] - 1).abs() <= 4)
      & (clip == state["phase_candidate_clip"])
      & (calls > 0)
    )
    evidence = torch.where(consistent, state["phase_evidence"] + 1, 1).clamp_max(5)
    state["phase_candidate"] = observed
    state["phase_candidate_clip"] = clip
    state["phase_evidence"] = evidence
    # Sustained evidence can repair an adjacent-second alias gradually.
    recover = (
      (evidence == 5) & (confidence >= 0.2) & (error.abs() > 8) & (error.abs() <= 65)
    )
    correction = torch.where(recover, 0.5 * error.clamp(-1, 1), correction)
    frame = torch.where(calls < STAGED_WARMUP_STEPS, observed, predicted + correction)
    state["frame"] = frame.clamp(0, self.scope_frames - 1)
    state["calls"] = (calls + 1).clamp_max(STAGED_WARMUP_STEPS)
    return clip.detach(), state["frame"].detach()

  def normalized_preview(self, reference: torch.Tensor) -> torch.Tensor:
    """Reuse the parent's last two statistics, or +8 twice for longer leads."""
    stats = self.geometry_normalizer
    width = 504 if self.t0_preview == "short-control" else 252
    future = reference[..., 1260:].unflatten(-1, (-1, width))
    return (
      (future - stats.mean[-width:]) / (stats.std[-width:] + stats.epsilon)
    ).flatten(-2)

  def action_features(
    self,
    x: torch.Tensor,
    h: torch.Tensor,
    reference: torch.Tensor,
    staged: tuple[torch.Tensor, torch.Tensor] | None = None,
    *,
    intervention: str = "none",
    offset: int = 0,
    detach_residual: bool = False,
    reset_conf: torch.Tensor | None = None,
    slow: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    arm = self.arm
    current = x[..., -93:]
    extra = None
    if arm == "t0":
      x = torch.cat((x, self.geometry_normalizer(reference[..., :1260])), -1)
      if self.t0_preview != "none":
        extra = self.preview_projection(self.normalized_preview(reference))
    elif arm in MOE_ARMS:
      if arm != "moe-t1":
        assert staged is not None
        clip, frame = staged
      else:
        clip, frame = reference[..., 0].long(), reference[..., 1]
      clip, frame = self._intervene(clip, frame, reference, intervention, offset)
      # Match CUDA's FP32 scalar division on every backend. A traced tensor
      # divisor can round one ULP differently before the high-frequency features.
      phase = frame.float().unsqueeze(-1) * (1.0 / self.scope_frames)
      extra = self.expert_projection(self.experts(clip, phase))
      if arm == "staged" and intervention != "zero-residual":
        extra = extra + self.residual(h.detach() if detach_residual else h)
    elif arm in ("spec-t1", "explicit", "hybrid"):
      if arm == "spec-t1":
        clip = F.one_hot(reference[..., 0].long(), 9).to(x.dtype)
        phase = reference[..., 1:2] / reference[..., 2:3]
      else:
        clip, phase = self.coordinates(h)
        if self.detach_explicit:
          clip, phase = clip.detach(), phase.detach()
      if intervention in ("true-id", "true-both", "wrong-id"):
        clip = F.one_hot(
          (reference[..., 0].long() + int(intervention == "wrong-id")) % 9, 9
        ).to(x.dtype)
      if intervention in ("true-phase", "true-both", "phase-shift"):
        phase = (reference[..., 1:2] + offset).clamp_min(0).minimum(
          reference[..., 2:3]
        ) / reference[..., 2:3]
      x = torch.cat((x, clip, fourier(phase, self.frequencies)), -1)
      if arm == "hybrid" and intervention != "zero-residual":
        extra = self.residual(h)
    elif arm == "known-clip":
      clip = (reference[..., 0].long() + int(intervention == "wrong-id")) % 9
      x = torch.cat((x, h, F.one_hot(clip, 9).to(x.dtype)), -1)
    elif arm in DETACHED:
      physical, future = self.estimator_outputs(h)
      estimates = torch.cat(
        (physical[..., :43], physical[..., 43:].sigmoid(), future), -1
      )
      x = torch.cat((x, F.linear(estimates.detach(), self.projection)), -1)
    elif arm != "t0":
      x = torch.cat((x, h), -1)
    initial = self.trunk[0](x)
    if self.t0_preview != "none":
      # The saved T0 has 512 first-layer units. Extend its preactivation to
      # 1024 with zeros, then sum the two ELU banks into the inherited layer.
      # ELU(0) = 0 gives exact parent parity without resizing any saved weights.
      initial = F.pad(initial, (0, 512))
    if extra is not None:
      initial = initial + extra
    if arm in RESET_ARMS:
      # Keep TorchScript from fusing the addition with ELU after its first
      # CUDA call. Fused ELU rounds differently on identical observations.
      initial = initial.contiguous()
    activated = self.trunk[1](initial)
    if self.t0_preview != "none":
      activated = activated[..., :512] + activated[..., 512:]
    latent = self.trunk[5](self.trunk[4](self.trunk[3](self.trunk[2](activated))))
    mean = self.trunk[6](latent)
    if self.graft is not None:
      assert slow is not None
      parent = mean
      if intervention != "zero-graft":
        mean = parent + self.motor_graft(slow, current)
      return mean, parent, h
    if arm == "reset-residual":
      # Return the exact frozen base action for rollout replay and the anchor.
      parent = mean
      if intervention != "zero-residual":
        assert reset_conf is not None
        mean = parent + self.motor_residual(h, x, reset_conf)
      return mean, parent, h
    return mean, latent, h

  @staticmethod
  def _intervene(
    clip: torch.Tensor,
    frame: torch.Tensor,
    reference: torch.Tensor,
    intervention: str,
    offset: int,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    if intervention in ("true-id", "true-both", "wrong-id"):
      clip = (reference[..., 0].long() + int(intervention == "wrong-id")) % 9
    if intervention in ("true-phase", "true-both", "phase-shift"):
      frame = (reference[..., 1] + offset).clamp_min(0).minimum(reference[..., 2])
    return clip, frame

  def observe(
    self,
    raw: torch.Tensor,
    state: MemoryState,
    replay: torch.Tensor | None = None,
    intervention: str = "none",
    dense: bool = False,
  ):
    state = dict(state)
    x = self.normalizer(raw)
    staged = None
    if self.arm == "reset-residual":
      clip, frame, conf, margin = self.reset_estimator.with_confidence(
        raw,
        ~state["seen"],
        state["clip"],
        state["frame"],
        state["reset_conf"],
        state["reset_margin"],
      )
      state.update(clip=clip, frame=frame, reset_conf=conf, reset_margin=margin)
      staged = clip, frame
    elif self.arm == "reset-moe":
      staged = self.reset_estimator(raw, ~state["seen"], state["clip"], state["frame"])
      state["clip"], state["frame"] = staged
    if self.has_history:
      past = select_rows(
        state["seen"], state["history"], raw[:, None].expand(-1, 2, -1)
      )
      state["history"] = torch.cat((past[:, 1:], raw[:, None]), 1)
      state["seen"] = torch.ones_like(state["seen"])
      prop = torch.cat((self.normalizer(past), x[:, None]), 1).flatten(1)
    else:
      prop = x
    h = x[:, :0]
    eviction = torch.full_like(raw[:, 0], NO_EVICTION, dtype=torch.uint8)
    if self.arm == "reset-residual":
      h = state["h"] = self.residual_cell(self.input_encoder(x), state["h"])
    elif self.recurrent:
      encoded = self.estimator_normalizer(raw) if self.arm in DETACHED else x
      _, hidden = self.gru(encoded.unsqueeze(0), state["h"].unsqueeze(0))
      h = state["h"] = hidden.squeeze(0)
    if self.memory_mode is not None:
      fast, slow, state, eviction = self.memory(
        x, raw, state, replay, intervention, dense
      )
      if self.graft is None:
        prop, h = fast, slow
    if self.arm == "staged":
      staged = self._staged_coordinates(h, state)
      if self.graft:
        state["route_clip"] = staged[0]
    return prop, h, staged, state, eviction

  def step(
    self,
    x: torch.Tensor,
    state: MemoryState,
    reference: torch.Tensor,
    intervention: str = "none",
    offset: int = 0,
  ):
    prop, h, staged, state, slot = self.observe(x, state, intervention=intervention)
    action, latent, h = self.action_features(
      prop,
      h,
      reference,
      staged,
      intervention=intervention,
      offset=offset,
      reset_conf=state.get("reset_conf"),
      slow=state.get("slow_readout"),
    )
    return action, latent, h, state, slot


class BlindDeploymentActor(nn.Module):
  """Pure sensor policy. All episode state is explicit and supplied by the caller."""

  def __init__(self, core: PolicyCore):
    super().__init__()
    if core.arm in ORACLES:
      raise ValueError(
        f"{core.arm} needs oracle inputs and cannot be exported as blind"
      )
    self.core = core

  def init_state(self, batch_size: int, device: torch.device | str) -> MemoryState:
    return self.core.initial(torch.zeros(batch_size, 93, device=device))

  def step(
    self, x93: torch.Tensor, state: MemoryState
  ) -> tuple[torch.Tensor, MemoryState]:
    prop, hidden, staged, state, _ = self.core.observe(x93, state, dense=True)
    action, _, _ = self.core.action_features(
      prop,
      hidden,
      x93[:, :0],
      staged,
      reset_conf=state.get("reset_conf"),
      slow=state.get("slow_readout"),
    )
    return action, state


class _ScriptedExport(nn.Module):
  initial_state: dict[str, torch.Tensor]

  def __init__(self, traced, initial: MemoryState):
    super().__init__()
    self.traced = traced
    self.initial_state = initial

  @torch.jit.export
  def init_state(
    self, batch_size: int, device: torch.device
  ) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for name, value in self.initial_state.items():
      state[name] = (
        value.to(device).expand([batch_size] + list(value.shape[1:])).clone()
      )
    return state

  @torch.jit.export
  def step(
    self,
    x93: torch.Tensor,
    state: dict[str, torch.Tensor],
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    return self.traced.step(x93, state)


def export_actor(core: PolicyCore, path: Path) -> None:
  actor = BlindDeploymentActor(deepcopy(core).cpu().eval())
  if core.arm in RESET_ARMS:
    # Preserve the empty-reset branch inside the traced motor controller.
    actor.core.set_submodule(
      "reset_estimator", torch.jit.script(actor.core.reset_estimator)
    )
  with torch.no_grad():
    x = torch.zeros(1, 93)
    state = actor.init_state(1, "cpu")
    traced = torch.jit.trace_module(actor, {"step": (x, state)}, strict=False)
    torch.jit.script(_ScriptedExport(traced, state)).save(str(path))
