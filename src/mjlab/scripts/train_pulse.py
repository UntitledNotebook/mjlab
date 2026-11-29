"""Distill a frozen ScaleTrack motion tracker into a PULSE latent controller."""

import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import torch
import tyro
from torch.distributed import (
  broadcast_object_list,
  destroy_process_group,
  get_rank,
  init_process_group,
  is_initialized,
)

from mjlab import TYRO_FLAGS
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.pulse.env_cfg import pulse_env_cfg, pulse_observations
from mjlab.tasks.pulse.model import PulseModel, PulseModelCfg
from mjlab.tasks.pulse.runner import PulseRunner, PulseRunnerCfg
from mjlab.tasks.pulse.teacher import load_teacher
from mjlab.tasks.scaletrack.mdp import motion
from mjlab.tasks.scaletrack.motion import ScaleTrackMotionCfg
from mjlab.tasks.scaletrack.rl import TransformerCfg
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends


@dataclass
class PulseTrainCfg:
  teacher_checkpoint: Path
  """A native ScaleTrack or published ScaleBFM XL checkpoint."""
  motion_file: Path
  """A 50 Hz ScaleTrack motion NPZ or a weighted YAML manifest."""
  device: str = "cuda:0"
  """Simulation device. Under torchrun, CUDA devices are assigned by local rank."""
  num_envs: int = 2048
  """Number of environments per worker."""
  seed: int = 42
  mode_index: int | None = None
  """A fixed ScaleTrack tracking mode from 0 to 7. None samples all modes."""
  pool_size_mib: int | None = 512
  """Approximate GPU motion pool size in MiB. None loads all clips."""
  pool_refresh_iterations: int = 100
  resume: Path | None = None
  """A PULSE training checkpoint. max_iterations counts updates across runs."""
  log_root: Path = Path("logs/pulse")
  model: PulseModelCfg = field(default_factory=PulseModelCfg)
  runner: PulseRunnerCfg = field(default_factory=PulseRunnerCfg)


def train_pulse(cfg: PulseTrainCfg) -> Path:
  configure_torch_backends()
  device = torch.device(cfg.device)
  distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
  if distributed and device.type == "cuda":
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
  if device.type == "cuda" and device.index is not None:
    torch.cuda.set_device(device)
  if distributed:
    init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
  try:
    return _train_pulse(cfg, device)
  finally:
    if distributed:
      destroy_process_group()


def _train_pulse(cfg: PulseTrainCfg, device: torch.device) -> Path:
  distributed = is_initialized()
  rank = get_rank() if distributed else 0
  env_cfg = pulse_env_cfg()
  env_cfg.scene.num_envs = cfg.num_envs
  env_cfg.seed = cfg.seed + rank
  motion_cfg = env_cfg.commands["motion"]
  assert isinstance(motion_cfg, ScaleTrackMotionCfg)
  motion_cfg.motion_file = str(cfg.motion_file.resolve())
  motion_cfg.mode_index = cfg.mode_index
  motion_cfg.pool_size_mib = cfg.pool_size_mib
  motion_cfg.pool_refresh_iterations = cfg.pool_refresh_iterations
  log_dir_name = [datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")]
  if distributed:
    broadcast_object_list(log_dir_name, src=0)
  log_dir = cfg.log_root.resolve() / log_dir_name[0]

  env = ManagerBasedRlEnv(cfg=env_cfg, device=str(device))
  try:
    obs, _ = env.reset()
    observations = pulse_observations(obs, env.num_envs)
    num_actions = env.action_manager.total_action_dim
    teacher = load_teacher(
      cfg.teacher_checkpoint,
      observations,
      num_actions,
      TransformerCfg(),
      device,
      short_attention=cfg.model.short_attention,
    )
    model = PulseModel(observations, num_actions, cfg.model).to(device)
    runner = PulseRunner(env, model, teacher, observations, cfg.runner, log_dir)
    if cfg.resume is not None:
      runner.load(cfg.resume)
    motion(env).schedule_pool_refresh(cfg.runner.num_steps_per_env)
    if rank == 0:
      train_params = asdict(cfg)
      for key in ("teacher_checkpoint", "motion_file", "log_root", "resume"):
        path = train_params[key]
        if path is not None:
          train_params[key] = str(path.resolve())
      train_params["world_size"] = runner.world_size
      dump_yaml(log_dir / "params" / "train.yaml", train_params)
      dump_yaml(log_dir / "params" / "env.yaml", asdict(env_cfg))
      print(
        f"[PULSE] {env.num_envs} environments per worker, "
        f"{runner.world_size} {device.type} worker(s), logs at {log_dir}",
        flush=True,
      )
    runner.learn()
  finally:
    env.close()
  return log_dir


def main() -> None:
  train_pulse(tyro.cli(PulseTrainCfg, config=TYRO_FLAGS))


if __name__ == "__main__":
  main()
