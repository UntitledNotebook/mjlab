"""Nine-clip G1 tracking tasks."""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import FULL_TASK, TASKS, make_env_cfg
from .rl import BlindOptions, BlindTrackingRunner, make_runner_cfg

for task in TASKS:
  register_mjlab_task(
    task_id=task,
    env_cfg=make_env_cfg(task),
    play_env_cfg=make_env_cfg(task, play=True),
    rl_cfg=make_runner_cfg(BlindOptions(full=task == FULL_TASK)),
    runner_cls=BlindTrackingRunner,
  )
