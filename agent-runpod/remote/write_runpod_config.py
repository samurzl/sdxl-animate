#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG = REPO_ROOT / "configs" / "sdxl_temporal_adapter.yaml"
OUTPUT_CONFIG = REPO_ROOT / "agent-runpod" / ".generated" / "runpod_train.yaml"


def env_bool(name: str, default: bool | None = None) -> bool | None:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def main() -> None:
    with BASE_CONFIG.open() as handle:
        config = yaml.safe_load(handle)

    checkpoint_path = os.getenv("SDXL_MODEL_DIR", "/workspace/models/sdxl-base-1.0")
    manifest = os.getenv("RUNPOD_MANIFEST", "examples/manifest.jsonl")
    output_dir = os.getenv("RUNPOD_OUTPUT_DIR", "runs/runpod-sdxl-temporal-adapter")

    config.setdefault("checkpoint", {})
    config["checkpoint"]["path"] = checkpoint_path
    config["checkpoint"]["single_file"] = env_bool(
        "RUNPOD_CHECKPOINT_SINGLE_FILE",
        default=checkpoint_path.endswith((".safetensors", ".ckpt", ".pt", ".pth")),
    )
    config["checkpoint"]["local_files_only"] = True

    config.setdefault("dataset", {})
    config["dataset"]["manifest"] = manifest
    config["output_dir"] = output_dir
    config["device"] = os.getenv("RUNPOD_DEVICE", "cuda")

    OUTPUT_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CONFIG.open("w") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)

    print(f"Wrote {OUTPUT_CONFIG.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
