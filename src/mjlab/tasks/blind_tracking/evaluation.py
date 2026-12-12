"""Counter-keyed evaluation draws, startup perturbations and export isolation."""

import hashlib
import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields

from .motion import BlindTrackingMotion

SUITE_VERSION = "blind9-v1"
SUITE_SEEDS = {"dev": 710221, "fresh": 995231}


def clip_direction(name: str) -> str:
  return Path(name).name.split("_")[0]


@dataclass(frozen=True)
class Trial:
  clip: int
  condition: str
  repeat: int
  start: int
  decile: int = -1

  @property
  def family(self) -> str:
    if self.condition in ("F1", "F2"):
      return "frame-zero-noisy"
    if self.condition.startswith("RSI"):
      return "rsi"
    return self.condition


def draw_key(seed: int, clip: int, condition: str, trial: int) -> int:
  payload = f"{SUITE_VERSION}:{seed}:{clip}:{condition}:{trial}".encode()
  return int.from_bytes(hashlib.blake2s(payload, digest_size=4).digest(), "little")


def counter_uniform(
  keys: torch.Tensor, step: int, channel: int, width: int = 1
) -> torch.Tensor:
  """A 32-bit counter hash, evaluated with integer operations on CPU or CUDA."""
  lanes = torch.arange(width, device=keys.device)
  mask = (1 << 32) - 1
  x = (keys[:, None] ^ (step * 0x9E3779B9 + (channel + lanes) * 0x85EBCA6B)) & mask
  x = ((x ^ (x >> 16)) * 0x7FEB352D) & mask
  x = ((x ^ (x >> 15)) * 0x846CA68B) & mask
  return ((x ^ (x >> 16)) >> 8).float() / (1 << 24)


def make_draws(suite: str, lengths: list[int], quick: bool) -> dict:
  seed = SUITE_SEEDS[suite]
  trials: list[Trial] = []
  repeat_count = 1 if quick else 32
  for condition, repeats in (
    ("F0", 1),
    ("F1", repeat_count),
    ("F2", repeat_count),
    ("Neutral-Reset", 1),
  ):
    trials.extend(
      Trial(clip, condition, repeat, 0)
      for clip in range(len(lengths))
      for repeat in range(repeats)
    )
  # Share designated RSI frames across conditions. The push margin also makes
  # every later diagnostic horizon reachable from the very same reset.
  for clip, length in enumerate(lengths):
    legal = length - 550
    for decile in range(10 if not quick else 2):
      count = 1 if quick else (26 if (decile - clip) % 10 < 6 else 25)
      first = decile * legal // 10
      last = (decile + 1) * legal // 10
      keys = torch.tensor(
        [draw_key(seed, clip, "rsi", 100 * decile + index) for index in range(count)]
      )
      frames = first + (counter_uniform(keys, 0, 10)[:, 0] * (last - first)).long()
      for index, frame in enumerate(frames.tolist()):
        for condition in ("RSI Clean", "RSI Noisy+DR+Jitter", "RSI 2s Push"):
          trials.append(Trial(clip, condition, 100 * decile + index, frame, decile))
  return {
    "version": SUITE_VERSION,
    "suite": suite,
    "seed": seed,
    "lengths": lengths,
    "quick": quick,
    "trials": [asdict(trial) for trial in trials],
  }


@requires_model_fields(
  "body_ipos",
  "body_mass",
  "body_inertia",
  "geom_friction",
  recompute=RecomputeLevel.set_const,
)
def keyed_startup_dr(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  keys: tuple[int, ...],
) -> None:
  assert env_ids is None
  robot = env.scene["robot"]
  key_tensor = torch.tensor(keys, device=env.device)
  model = env.sim.model
  torso_local, _ = robot.find_bodies("torso_link")
  hand_local, _ = robot.find_bodies(".*_wrist_yaw_link")
  geom_local, _ = robot.find_geoms(".*_collision")
  torso = robot.indexing.body_ids[torso_local]
  hands = robot.indexing.body_ids[hand_local]
  geoms = robot.indexing.geom_ids[geom_local]
  com = (2 * counter_uniform(key_tensor, 0, 100, 3) - 1) * key_tensor.new_tensor(
    [0.025, 0.05, 0.05], dtype=torch.float32
  )
  model.body_ipos[:, torso] = (
    env.sim.get_default_field("body_ipos")[torso] + com[:, None]
  )
  model.geom_friction[:, geoms, 0] = 0.3 + 0.9 * counter_uniform(
    key_tensor, 0, 200, len(geom_local)
  )
  mass = env.sim.get_default_field("body_mass")[hands]
  added = counter_uniform(key_tensor, 0, 300, len(hand_local))
  model.body_mass[:, hands] = mass + added
  model.body_inertia[:, hands] = (
    env.sim.get_default_field("body_inertia")[hands]
    * ((mass + added) / mass)[..., None]
  )
  robot.data.encoder_bias[:] = (
    counter_uniform(key_tensor, 0, 400, robot.num_joints) * 0.02 - 0.01
  )


def apply_noise(x: torch.Tensor, keys: torch.Tensor, step: int) -> torch.Tensor:
  unit = 2 * counter_uniform(keys, step, 500, 64) - 1
  scale = x.new_tensor([0.05] * 3 + [0.2] * 3 + [0.01] * 29 + [0.025] * 29)
  return torch.cat((x[:, :64] + unit * scale, x[:, 64:]), -1)


class MotionDiagnostics:
  """Evaluator-only movement on the exact scored prefix, excluding reset."""

  def __init__(self, cmd: BlindTrackingMotion, horizon: int):
    self.cmd = cmd
    self.previous = self._xy()
    self.samples = self.previous.new_zeros(len(self.previous), horizon, 6)

  def _xy(self) -> torch.Tensor:
    cmd = self.cmd
    ref = cmd.library.data["body_pos_w"][cmd.start_offsets + cmd.time_steps, 0, :2]
    return torch.stack((cmd.robot_body_pos_w[:, 0, :2], ref), dim=1)

  def record(self, step: int, finite: torch.Tensor) -> None:
    cmd = self.cmd
    xy = self._xy()
    travel = (xy - self.previous).norm(dim=-1)
    self.previous = xy
    speed = cmd.robot.data.joint_vel[:, cmd.joint_ids].norm(dim=-1)
    ref = cmd.library.data["joint_vel"][cmd.start_offsets + cmd.time_steps].norm(dim=-1)
    planar = cmd.robot_body_lin_vel_w[:, 0, :2].norm(dim=-1)
    still = (speed < 0.2) & (planar < 0.05)
    row = torch.stack(
      (travel[:, 0], travel[:, 1], speed, ref, still.float(), finite.float()), -1
    )
    self.samples[:, step] = torch.where(finite[:, None], row, 0.0)

  def rows(self) -> list[dict]:
    # A moving window has all 150 scored steps and at least 0.30 m of travel
    # in the reference. Short failures have no complete three-second window.
    output = []
    for samples in self.samples.cpu():
      travel, ref, speed, target, still, count = samples.sum(0).tolist()
      window_ratio = None
      if count >= 150:
        windows = samples.unfold(0, 150, 1).sum(-1)
        active = (windows[:, 5] == 150) & (windows[:, 1] >= 0.30)
        if active.any():
          window_ratio = float((windows[active, 0] / windows[active, 1]).quantile(0.5))
      output.append(
        {
          "xy_m": travel,
          "reference_xy_m": ref,
          "xy_ratio": travel / ref if ref else None,
          "moving_xy_ratio": window_ratio,
          "joint_speed_ratio": speed / target if target else None,
          "still_percent": 100 * still / count if count else None,
        }
      )
    return output


def common_prefix(
  first_pos: torch.Tensor,
  second_pos: torch.Tensor,
  first_count: torch.Tensor,
  second_count: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  count = first_count.minimum(second_count)
  width = min(first_pos.shape[-1], second_pos.shape[-1])
  valid = torch.arange(width, device=count.device) < count[..., None]
  return (
    torch.where(valid, first_pos[..., :width], 0.0).sum(-1) / count.clamp_min(1),
    torch.where(valid, second_pos[..., :width], 0.0).sum(-1) / count.clamp_min(1),
    count,
  )


def isolated_export_check(actor_path: Path) -> None:
  """Exercise both ABI methods in an isolated process with a reference-open guard."""
  code = """
import ctypes
import os
import platform
import sys
from pathlib import Path

import torch

torch.set_num_threads(1)

# Landlock limits file reads by native TorchScript operators on supported Linux.
if sys.platform == 'linux' and platform.machine() in ('x86_64', 'aarch64'):
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.syscall(444, 0, 0, 1) >= 1:
        read_file = 1 << 2
        rule = ctypes.c_uint64(read_file)
        ruleset = libc.syscall(444, ctypes.byref(rule), ctypes.sizeof(rule), 0)
        assert ruleset >= 0, ctypes.get_errno()

        class PathRule(ctypes.Structure):
            _pack_ = 1
            _fields_ = [('access', ctypes.c_uint64), ('fd', ctypes.c_int32)]

        roots = (Path(sys.argv[1]).parent, Path(torch.__file__).parents[1],
                 Path(sys.base_prefix), Path('/usr/lib'), Path('/dev'))
        for root in roots:
            fd = os.open(root, os.O_PATH | os.O_CLOEXEC)
            path_rule = PathRule(read_file, fd)
            assert libc.syscall(445, ruleset, 1, ctypes.byref(path_rule), 0) == 0
            os.close(fd)
        assert libc.prctl(38, 1, 0, 0, 0) == 0
        assert libc.syscall(446, ruleset, 0) == 0
        os.close(ruleset)
        try:
            fd = os.open(sys.argv[2], os.O_RDONLY)
        except PermissionError:
            pass
        else:
            os.close(fd)
            raise AssertionError('The isolated actor can read a file outside its allowlist')

def audit(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes)):
        path = str(args[0])
        if path.endswith(('.npz', '.yaml', '.yml')) or '/motions/' in path:
            raise AssertionError(path)

sys.addaudithook(audit)
actor = torch.jit.load(sys.argv[1], map_location='cpu')
state = actor.init_state(3, torch.device('cpu'))
sensor = torch.zeros(3, 93)
sensor[:, 2] = -1
for step in range(7):
    action, next_state = actor.step(sensor, state)
    other, other_state = actor.step(sensor, state)
    assert action.shape == (3, 29) and action.isfinite().all()
    assert torch.equal(action, other)
    assert next_state.keys() == other_state.keys()
    assert all(torch.equal(next_state[k], other_state[k]) for k in state)
    state = next_state
different, _ = actor.step(sensor + 0.1, state)
same, _ = actor.step(sensor, state)
assert not torch.equal(different, same)
"""
  with tempfile.TemporaryDirectory(prefix="mjlab-blind-actor-") as folder:
    root = Path(folder)
    isolated = root / "actor-only"
    isolated.mkdir()
    destination = isolated / "actor.pt"
    shutil.copyfile(actor_path, destination)
    guard = root / "outside-allowlist"
    guard.touch()
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": ""}
    subprocess.run(
      [
        "uv",
        "run",
        "--no-sync",
        "--project",
        str(Path(__file__).resolve().parents[4]),
        "python",
        "-I",
        "-c",
        code,
        str(destination),
        str(guard),
      ],
      cwd=isolated,
      env=env,
      check=True,
    )
