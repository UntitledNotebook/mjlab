"""Configuration shared by the two nine-clip tasks."""

from pathlib import Path
from typing import Literal

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as common
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
  EventTermCfg,
  ObservationGroupCfg,
  ObservationTermCfg,
  RewardTermCfg,
  SceneEntityCfg,
  TerminationTermCfg,
)
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.scaletrack import mdp as scaletrack_mdp
from mjlab.tasks.scaletrack.g1 import ACTION_SCALE, JOINT_NAMES, robot_cfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.utils.noise import UniformNoiseCfg

from . import mdp
from .motion import DEFAULT_MOTION_FILE, BlindTrackingMotionCfg

EXCERPT_TASK = "Mjlab-BlindTrack9-Excerpt-G1-v0"
FULL_TASK = "Mjlab-BlindTrack9-Full-G1-v0"
TASKS = (EXCERPT_TASK, FULL_TASK)
COORDINATE_ARMS = ("spec-t1", "known-clip", "moe-t1")


def resolve_motion_file(path: str) -> str:
  if path == DEFAULT_MOTION_FILE:
    return str(Path(__file__).resolve().parents[4] / path)
  return str(Path(path).resolve())


def make_env_cfg(
  task: str,
  arm: str = "blind",
  *,
  motion_file: str = DEFAULT_MOTION_FILE,
  play: bool = False,
  noise: bool | None = None,
  dr: bool | None = None,
  jitter: bool | None = None,
  sampler: Literal["uniform", "hard", "event-hard"] = "uniform",
  teacher_geometry: bool = False,
  t0_preview: str = "none",
) -> ManagerBasedRlEnvCfg:
  if task not in TASKS:
    raise ValueError(f"Unknown blind tracking task {task!r}")
  full = task == FULL_TASK
  if t0_preview != "none" and not (arm == "t0" or teacher_geometry):
    raise ValueError("Preview geometry is only available to a T0 actor or teacher")
  if sampler == "event-hard" and (not full or play):
    raise ValueError("event-hard requires full training motions")
  noise = not play if noise is None else noise
  dr = not play if dr is None else dr
  jitter = not play if jitter is None else jitter
  cfg = make_tracking_env_cfg()
  cfg.sim.njmax = 512
  cfg.scene.num_envs = 9 if play else (2048 if full else 4096)
  cfg.scene.entities = {"robot": robot_cfg()}
  cfg.viewer.body_name = "pelvis"
  cfg.episode_length_s = 1e9 if full or play else 15.0
  cfg.actions["joint_pos"] = JointPositionActionCfg(
    entity_name="robot",
    actuator_names=JOINT_NAMES,
    preserve_order=True,
    scale=ACTION_SCALE,
    use_default_offset=True,
  )
  cfg.commands = {
    "motion": BlindTrackingMotionCfg(
      motion_file=resolve_motion_file(motion_file),
      full=full,
      play=play,
      rsi_jitter=jitter,
      sampler=sampler,
      preview_offsets=mdp.T0_PREVIEWS[t0_preview],
      resampling_time_range=(1e9, 1e9),
      debug_vis=True,
    )
  }
  joints = SceneEntityCfg("robot", joint_names=JOINT_NAMES, preserve_order=True)
  actor_terms = {
    "gravity": ObservationTermCfg(
      func=common.projected_gravity, noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05)
    ),
    "gyro": ObservationTermCfg(
      func=common.base_ang_vel, noise=UniformNoiseCfg(n_min=-0.2, n_max=0.2)
    ),
    "joint_pos": ObservationTermCfg(
      func=common.joint_pos_rel,
      params={"asset_cfg": joints, "biased": True},
      noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01),
    ),
    "joint_vel": ObservationTermCfg(
      func=common.joint_vel_rel,
      params={"asset_cfg": joints},
      scale=0.05,
      noise=UniformNoiseCfg(n_min=-0.5, n_max=0.5),
    ),
    "last_action": ObservationTermCfg(func=common.last_action),
  }
  cfg.observations = {
    "actor": ObservationGroupCfg(terms=actor_terms, enable_corruption=noise),
    "critic": ObservationGroupCfg(
      terms={
        "body_state": ObservationTermCfg(func=mdp.critic_body_state, history_length=3),
        "clean_proprioception": ObservationTermCfg(
          func=mdp.proprioception, params={"asset_cfg": joints}, history_length=3
        ),
        "future_geometry": ObservationTermCfg(
          func=mdp.aligned_future_geometry, params={"privileged": True}
        ),
        "clip_phase": ObservationTermCfg(func=mdp.clip_phase),
      }
    ),
  }
  if arm in COORDINATE_ARMS or (arm == "staged" and teacher_geometry):
    cfg.observations["reference"] = ObservationGroupCfg(
      terms={"coordinates": ObservationTermCfg(func=mdp.coordinates)}
    )
  if arm == "t0" or teacher_geometry:
    cfg.observations["geometry"] = ObservationGroupCfg(
      terms={"future_geometry": ObservationTermCfg(func=mdp.aligned_future_geometry)}
    )
  if not play:
    cfg.scene.sensors = (
      *cfg.scene.sensors,
      *(
        ContactSensorCfg(
          name=f"{side}_foot_terrain",
          primary=ContactMatch(
            mode="subtree", pattern=f"{side}_ankle_roll_link", entity="robot"
          ),
          secondary=ContactMatch(mode="body", pattern="terrain"),
          fields=("found", "force"),
          reduce="netforce",
          num_slots=1,
        )
        for side in ("left", "right")
      ),
    )
    cfg.observations["aux_targets"] = ObservationGroupCfg(
      concatenate_terms=False,
      terms={
        "indices": ObservationTermCfg(func=mdp.decision_indices),
        "physical": ObservationTermCfg(func=mdp.physical_targets),
      },
    )

  cfg.rewards = {
    "local_root_height": RewardTermCfg(
      func=mdp.local_root_height, weight=0.5, params={"std": 0.25}
    ),
    "local_root_ori": RewardTermCfg(
      func=mdp.local_root_ori, weight=0.5, params={"std": 0.4}
    ),
    "local_body_pos": RewardTermCfg(
      func=mdp.local_body_pos, weight=1.0, params={"std": 0.3}
    ),
    "local_body_rot": RewardTermCfg(
      func=mdp.local_body_rot, weight=1.0, params={"std": 0.4}
    ),
    "local_body_lin_vel": RewardTermCfg(
      func=mdp.local_body_lin_vel, weight=1.0, params={"std": 1.0}
    ),
    "local_body_ang_vel": RewardTermCfg(
      func=mdp.local_body_ang_vel, weight=1.0, params={"std": 3.14}
    ),
    "action_rate_l2": cfg.rewards["action_rate_l2"],
    "joint_pos_limits": cfg.rewards["joint_limit"],
    "is_alive": RewardTermCfg(func=common.is_alive, weight=1.0),
  }
  cfg.terminations = {
    "tracking_failed": TerminationTermCfg(func=mdp.tracking_failed),
    "motion_end": TerminationTermCfg(func=mdp.motion_end),
    "nonfinite": TerminationTermCfg(func=common.nan_detection),
  }
  if not full and not play:
    cfg.terminations["time_out"] = TerminationTermCfg(
      func=common.time_out, time_out=True
    )
  cfg.events.pop("push_robot")
  if dr:
    cfg.events["base_com"].params["asset_cfg"] = SceneEntityCfg(
      "robot", body_names="torso_link"
    )
    friction = cfg.events.pop("foot_friction")
    friction.params["asset_cfg"] = SceneEntityCfg("robot", geom_names=".*_collision")
    friction.params["shared_random"] = False
    cfg.events["friction"] = friction
    cfg.events["hand_mass"] = EventTermCfg(
      func=scaletrack_mdp.randomize_hand_mass,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=".*_wrist_yaw_link"),
        "added_mass_range": (0.0, 1.0),
      },
    )
  else:
    for name in ("base_com", "encoder_bias", "foot_friction"):
      cfg.events.pop(name)
  return cfg
