"""Validated training and evaluator checkpoints for the nine-clip policies."""

import json
from pathlib import Path

import torch

from .env_cfg import FULL_TASK
from .motion import file_sha256, validate_motions
from .rl import BlindActor, BlindOptions


def checkpoint_path(path: str) -> Path:
  location = Path(path)
  return location / "final.pt" if location.is_dir() else location


def source_manifest(checkpoint: Path, arm: str, task: str, fingerprints: dict) -> dict:
  manifest = json.loads((checkpoint.parent / "run_manifest.json").read_text())
  if (manifest["task"], manifest["arm"]) != (task, arm):
    raise ValueError(f"{checkpoint} is not a same-scope {arm} run")
  validate_motions(fingerprints, manifest["motion"])
  return manifest


def saved_option(path: str, key: str) -> str:
  run = checkpoint_path(path).parent
  return json.loads((run / "run_manifest.json").read_text())["options"].get(key, "none")


def saved_preview(path: str) -> str:
  return saved_option(path, "t0_preview")


def load_source(
  path: str, arm: str, task: str, device: str, fingerprints: dict
) -> tuple[BlindActor, dict]:
  checkpoint = checkpoint_path(path)
  manifest = source_manifest(checkpoint, arm, task, fingerprints)
  options = BlindOptions(
    arm,
    task == FULL_TASK,
    t0_preview=manifest["options"].get("t0_preview", "none"),
    reset_refine=manifest["options"].get("reset_refine", "none"),
  )
  data = torch.load(checkpoint, map_location=device, weights_only=True)
  options.validate_preview(data)
  options.match_checkpoint_hierarchy(data)
  model = BlindActor(options).to(device).eval()
  model.load_state_dict(data["actor_state_dict"])
  model.requires_grad_(False)
  return model, {
    "checkpoint": str(checkpoint.resolve()),
    "sha256": file_sha256(checkpoint),
    "arm": arm,
    "t0_preview": options.t0_preview,
    "seed": manifest["seed"],
    "recipe": manifest["cli"]["recipe"],
    # A teacher may be an intermediate continuation checkpoint.
    "global_transitions": data.get("infos", {}).get(
      "global_transitions", manifest["global_transitions"]
    ),
  }
