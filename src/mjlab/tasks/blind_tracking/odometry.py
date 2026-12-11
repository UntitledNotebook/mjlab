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

  def forward(
    self, x: torch.Tensor, state: dict[str, torch.Tensor]
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    gyro = x[:, 3:6]
    tilt = tilt_from_gravity(x[:, :3])
    q = x[:, 6:35]
    q = q.scatter_add(
      1,
      self.kinematics.joint_indices.flatten().expand(x.shape[0], -1),
      self.standing.repeat(2).expand(x.shape[0], -1),
    )
    feet_body = self.kinematics(q)
    feet = quat_apply(tilt[:, None].expand(-1, 2, -1), feet_body)[..., :2]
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
    displacement = d0 + (d0.norm(dim=-1, keepdim=True) + 0.01 * flight) * (
      self.correction(h).tanh()
    )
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


def relative_pose(anchor: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
  return torch.cat(
    (
      rotate_xy(-anchor[..., 2], point[..., :2] - anchor[..., :2]),
      wrap(point[..., 2] - anchor[..., 2]).unsqueeze(-1),
    ),
    -1,
  )


def odometry_loss(
  predicted: torch.Tensor,
  target: torch.Tensor,
  contacts: torch.Tensor,
  labels: torch.Tensor,
  dones: torch.Tensor,
) -> torch.Tensor:
  episode = torch.cat((torch.zeros_like(dones[:1]), dones), 0).long().cumsum(dim=0)
  losses = []
  for lag in (1, 25, 100, 192):
    estimated = relative_pose(predicted[:-lag], predicted[lag:])
    actual = relative_pose(target[:-lag], target[lag:])
    valid = episode[lag:] == episode[:-lag]
    delta = estimated - actual
    error = F.smooth_l1_loss(
      delta[..., :2] / 0.05, torch.zeros_like(delta[..., :2]), reduction="none"
    ).mean(-1) + (1 - delta[..., 2].cos())
    losses.append(torch.where(valid, error, 0.0).sum() / valid.sum().clamp_min(1))
  return (
    losses[0]
    + 10 * torch.stack(losses[1:]).mean()
    + (F.binary_cross_entropy_with_logits(contacts, labels))
  )
