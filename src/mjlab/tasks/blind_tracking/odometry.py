"""Causal G1 stance-foot odometry from the deployment sensor vector."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from mjlab.utils.lab_api.math import quat_apply, quat_mul


def rotate_xy(angle: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
  c, s = angle.cos(), angle.sin()
  x, y = xy.unbind(-1)
  return torch.stack((c * x - s * y, s * x + c * y), -1)


def wrap(angle: torch.Tensor) -> torch.Tensor:
  return torch.atan2(angle.sin(), angle.cos())


def tilt_from_gravity(gravity: torch.Tensor) -> torch.Tensor:
  """Return the zero-yaw R_y(pitch) R_x(roll) quaternion."""
  gx, gy, gz = gravity.unbind(-1)
  roll = 0.5 * torch.atan2(-gy, -gz)
  pitch = 0.5 * torch.atan2(gx, torch.sqrt(gy.square() + gz.square()))
  cr, sr, cp, sp = roll.cos(), roll.sin(), pitch.cos(), pitch.sin()
  return torch.stack((cr * cp, sr * cp, cr * sp, -sr * sp), -1)


def gyro_half_step(gyro: torch.Tensor) -> torch.Tensor:
  half_angle = 0.005 * gyro.norm(dim=-1, keepdim=True)
  xyz = 0.005 * torch.sinc(half_angle / math.pi) * gyro
  return torch.cat((half_angle.cos(), xyz), dim=-1)


def heading_step(
  previous_tilt: torch.Tensor, previous_gyro: torch.Tensor, gyro: torch.Tensor
) -> torch.Tensor:
  attitude = quat_mul(
    quat_mul(previous_tilt, gyro_half_step(previous_gyro)), gyro_half_step(gyro)
  )
  w, x, y, z = attitude.unbind(-1)
  horizontal_x = 1 - 2 * (y.square() + z.square())
  horizontal_y = 2 * (x * y + w * z)
  visible = horizontal_x.square() + horizontal_y.square() > 1e-12
  return torch.atan2(
    torch.where(visible, horizontal_y, 0.0), torch.where(visible, horizontal_x, 1.0)
  )


class LegKinematics(nn.Module):
  """Unitree G1's six-joint leg chain ending at the sole site."""

  joint_indices: torch.Tensor
  translations: torch.Tensor
  mounting: torch.Tensor
  axes: torch.Tensor
  sole: torch.Tensor

  def __init__(self):
    super().__init__()
    self.register_buffer(
      "joint_indices", torch.tensor([[0, 3, 6, 9, 13, 17], [1, 4, 7, 10, 14, 18]])
    )
    self.register_buffer(
      "translations",
      torch.tensor(
        [
          [
            [0, 0.064452, -0.1027],
            [0, 0.052, -0.030465],
            [0.025001, 0, -0.12412],
            [-0.078273, 0.0021489, -0.17734],
            [0, -9.4445e-5, -0.30001],
            [0, 0, -0.017558],
          ],
          [
            [0, -0.064452, -0.1027],
            [0, -0.052, -0.030465],
            [0.025001, 0, -0.12412],
            [-0.078273, -0.0021489, -0.17734],
            [0, 9.4445e-5, -0.30001],
            [0, 0, -0.017558],
          ],
        ]
      ),
    )
    self.register_buffer(
      "mounting",
      F.normalize(
        torch.tensor(
          [
            [1, 0, 0, 0],
            [0.996179, 0, -0.0873386, 0],
            [1, 0, 0, 0],
            [0.996179, 0, 0.0873386, 0],
            [1, 0, 0, 0],
            [1, 0, 0, 0],
          ]
        ),
        dim=-1,
      ),
    )
    self.register_buffer("axes", torch.eye(3)[[1, 0, 2, 1, 1, 0]])
    self.register_buffer("sole", torch.tensor([0.04, 0, -0.037]))

  def forward(self, q: torch.Tensor) -> torch.Tensor:
    angles = 0.5 * q[..., self.joint_indices]
    rotation = torch.cat(
      (angles.cos().unsqueeze(-1), angles.sin().unsqueeze(-1) * self.axes), -1
    )
    orient = torch.ones_like(rotation[..., 0, :1]) * self.mounting[0]
    pos = torch.zeros_like(orient[..., :3])
    for index in range(6):
      pos = pos + quat_apply(orient, self.translations[:, index].expand_as(pos))
      orient = quat_mul(
        orient,
        quat_mul(self.mounting[index].expand_as(orient), rotation[..., index, :]),
      )
    return pos + quat_apply(orient, self.sole.expand_as(pos))


def bounded_step(
  d0: torch.Tensor, flight: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
  limit = 0.35 * d0.norm(p=2, dim=-1, keepdim=True) + 0.02 * flight
  return d0 + limit * residual / residual.norm(p=2, dim=-1, keepdim=True).clamp_min(1)


class Odometer(nn.Module):
  standing: torch.Tensor

  def __init__(self):
    super().__init__()
    self.kinematics = LegKinematics()
    self.contacts = nn.Sequential(nn.Linear(93, 64), nn.ELU(), nn.Linear(64, 2))
    self.gru = nn.GRUCell(97, 64)
    self.correction = nn.Linear(64, 2)
    nn.init.zeros_(self.correction.weight)
    nn.init.zeros_(self.correction.bias)
    self.register_buffer("standing", torch.tensor([-0.312, 0, 0, 0.669, -0.363, 0]))

  def initial(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
      "odom_pose": x.new_zeros((x.shape[0], 3)),
      "odom_gyro": x.new_zeros((x.shape[0], 3)),
      "odom_tilt": x.new_zeros((x.shape[0], 4)),
      "odom_feet": x.new_zeros((x.shape[0], 2, 2)),
      "odom_dxy": x.new_zeros((x.shape[0], 2)),
      "odom_delta": x.new_zeros((x.shape[0],)),
      "odom_h": x.new_zeros((x.shape[0], 64)),
      "odom_seen": x.new_zeros((x.shape[0],), dtype=torch.bool),
    }

  def _kinematics(
    self, x: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gyro = x[..., 3:6]
    tilt = tilt_from_gravity(x[..., :3])
    q = x[..., 6:35].scatter_add(
      -1,
      self.kinematics.joint_indices.flatten().expand(*x.shape[:-1], -1),
      self.standing.repeat(2).expand(*x.shape[:-1], -1),
    )
    feet_body = self.kinematics(q)
    feet = quat_apply(tilt.unsqueeze(-2).expand(*tilt.shape[:-1], 2, 4), feet_body)
    return gyro, tilt, feet[..., :2]

  def forward(
    self, x: torch.Tensor, state: dict[str, torch.Tensor]
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    gyro, tilt, feet = self._kinematics(x)
    seen = state["odom_seen"]
    last_tilt = torch.where(seen[:, None], state["odom_tilt"], tilt)
    delta = heading_step(last_tilt, state["odom_gyro"], gyro)
    delta = torch.where(seen, delta, 0.0)
    contacts = self.contacts(x)
    stance = contacts.sigmoid()
    flight = (1 - stance).prod(dim=-1, keepdim=True)
    foot_step = state["odom_feet"] - rotate_xy(delta[:, None], feet)
    carry = rotate_xy(-state["odom_delta"], state["odom_dxy"])
    d0 = ((stance[..., None] * foot_step).sum(1) + flight * carry) / (
      1 + stance.prod(-1, keepdim=True)
    )
    d0 = torch.where(seen[:, None], d0, 0.0)
    h = self.gru(torch.cat((x, stance, d0), -1), state["odom_h"])
    displacement = bounded_step(d0, flight, self.correction(h).tanh())
    displacement = torch.where(seen[:, None], displacement, 0.0)
    position, yaw = state["odom_pose"][:, :2], state["odom_pose"][:, 2]
    pose = torch.cat(
      (position + rotate_xy(yaw, displacement), wrap(yaw + delta)[:, None]), -1
    )
    return contacts, {
      "odom_pose": pose,
      "odom_gyro": gyro,
      "odom_tilt": tilt,
      "odom_feet": feet,
      "odom_dxy": displacement,
      "odom_delta": delta,
      "odom_h": h,
      "odom_seen": torch.ones_like(seen),
    }

  def training_sequence(
    self,
    x: torch.Tensor,
    state: dict[str, torch.Tensor],
    dones: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Replay the differentiable odometer over an observation sequence."""
    gyro, tilt, feet = self._kinematics(x)
    seen = torch.cat((state["odom_seen"][None], ~dones), dim=0)
    prev_tilt = torch.cat((state["odom_tilt"][None], tilt[:-1]), dim=0)
    prev_gyro = torch.cat((state["odom_gyro"][None], gyro[:-1]), dim=0)
    delta = torch.where(seen, heading_step(prev_tilt, prev_gyro, gyro), 0.0)
    prev_delta = torch.cat((state["odom_delta"][None], delta[:-1]), dim=0)
    prev_feet = torch.cat((state["odom_feet"][None], feet[:-1]), dim=0)
    contacts = self.contacts(x)
    stance = contacts.sigmoid()
    flight = (1 - stance).prod(dim=-1, keepdim=True)
    foot_step = prev_feet - rotate_xy(delta[..., None], feet)
    support = (stance[..., None] * foot_step).sum(-2)
    denom = 1 + stance.prod(-1, keepdim=True)
    # The last two GRU inputs depend on the displacement produced by the
    # previous GRU step. Batch the independent input projections first.
    weight = self.gru.weight_ih
    input_gates = F.linear(torch.cat((x, stance), -1), weight[:, :-2], self.gru.bias_ih)
    reset = F.pad(dones, (0, 0, 1, 0))
    increments = _odometry_increments(
      input_gates,
      weight[:, -2:],
      self.gru.weight_hh,
      self.gru.bias_hh,
      self.correction.weight,
      self.correction.bias,
      support,
      flight,
      denom,
      -prev_delta,
      seen,
      reset,
      state["odom_dxy"],
      state["odom_h"],
    )
    time = torch.arange(x.shape[0], device=x.device)[:, None]
    segment = torch.where(reset, time, 0).cummax(0).values
    initial_pose = torch.where((segment == 0)[..., None], state["odom_pose"], 0.0)
    yaw = wrap(initial_pose[..., 2] + _segment_sum(delta, segment))
    previous_yaw = torch.cat((state["odom_pose"][None, :, 2], yaw[:-1]), dim=0)
    world = rotate_xy(previous_yaw, increments)
    position = initial_pose[..., :2] + _segment_sum(world, segment)
    return torch.cat((position, yaw[..., None]), dim=-1), contacts


def _segment_sum(value: torch.Tensor, segment: torch.Tensor) -> torch.Tensor:
  prefix = value.cumsum(dim=0)
  exclusive = torch.cat((torch.zeros_like(prefix[:1]), prefix[:-1]))
  envs = torch.arange(value.shape[1], device=value.device)
  return prefix - exclusive[segment, envs]


@torch.jit.script
def _odometry_increments(
  input_gates: torch.Tensor,
  displacement_weight: torch.Tensor,
  hidden_weight: torch.Tensor,
  hidden_bias: torch.Tensor | None,
  correction_weight: torch.Tensor,
  correction_bias: torch.Tensor | None,
  support: torch.Tensor,
  flight: torch.Tensor,
  denom: torch.Tensor,
  carry_angle: torch.Tensor,
  seen: torch.Tensor,
  reset: torch.Tensor,
  displacement: torch.Tensor,
  hidden: torch.Tensor,
) -> torch.Tensor:
  increments = []
  carry_cos, carry_sin = carry_angle.cos(), carry_angle.sin()
  for t in range(input_gates.shape[0]):
    hidden = torch.where(reset[t, :, None], 0.0, hidden)
    dx, dy = displacement.unbind(-1)
    c, s = carry_cos[t], carry_sin[t]
    carry = torch.stack((c * dx - s * dy, s * dx + c * dy), -1)
    d0 = (support[t] + flight[t] * carry) / denom[t]
    d0 = torch.where(seen[t, :, None], d0, 0.0)
    inputs = input_gates[t] + F.linear(d0, displacement_weight)
    ir, iz, inn = inputs.chunk(3, -1)
    hr, hz, hn = F.linear(hidden, hidden_weight, hidden_bias).chunk(3, -1)
    candidate = (inn + (ir + hr).sigmoid() * hn).tanh()
    hidden = candidate + (iz + hz).sigmoid() * (hidden - candidate)
    residual = F.linear(hidden, correction_weight, correction_bias).tanh()
    displacement = bounded_step(d0, flight[t], residual)
    displacement = torch.where(seen[t, :, None], displacement, 0.0)
    increments.append(displacement)
  return torch.stack(increments)


def relative_pose(anchor: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
  return torch.cat(
    (
      rotate_xy(-anchor[..., 2], point[..., :2] - anchor[..., :2]),
      wrap(point[..., 2] - anchor[..., 2]).unsqueeze(-1),
    ),
    -1,
  )


def planar_target(physical: torch.Tensor) -> torch.Tensor:
  """Simulator XY and wrapped heading at the sensor decision time."""
  w, x, y, z = physical[..., 48:52].unbind(-1)
  heading = torch.atan2(2 * (x * y + w * z), 1 - 2 * (y.square() + z.square()))
  return torch.cat((physical[..., 45:47], heading[..., None]), -1)


def odometry_loss(
  predicted: torch.Tensor,
  target: torch.Tensor,
  contacts: torch.Tensor,
  labels: torch.Tensor,
  dones: torch.Tensor,
) -> torch.Tensor:
  episode = torch.cat((torch.zeros_like(dones[:1]), dones), 0).long().cumsum(dim=0)

  def lag_loss(lag: int):
    estimated = relative_pose(predicted[:-lag], predicted[lag:])
    actual = relative_pose(target[:-lag], target[lag:])
    valid = episode[lag:] == episode[:-lag]
    delta = estimated[..., :2] - actual[..., :2]
    error = F.smooth_l1_loss(
      delta / 0.05, torch.zeros_like(delta), reduction="none"
    ).mean(-1)
    return torch.where(valid, error, 0.0).sum() / valid.sum().clamp_min(1), valid.any()

  # Yaw comes entirely from gravity and gyro integration. Evaluate it separately.
  loss = lag_loss(1)[0] + F.binary_cross_entropy_with_logits(contacts, labels)
  lags = (25, 50, 100, 192, 250, 750, 1000, 2000, 3000)
  terms = [lag_loss(lag) for lag in lags if lag < predicted.shape[0]]
  if terms:
    losses, available = zip(*terms, strict=True)
    loss = loss + 10 * torch.stack(losses).sum() / torch.stack(
      available
    ).sum().clamp_min(1)
  return loss
