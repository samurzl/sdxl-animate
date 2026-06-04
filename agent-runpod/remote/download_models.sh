#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

if [[ -f .venv/bin/activate ]]; then
  source .venv/bin/activate
fi

python -m pip install --upgrade huggingface_hub

python - <<'PY'
from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import snapshot_download


def csv_env(name: str) -> list[str] | None:
    value = os.getenv(name, "").strip()
    if not value:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


model_id = os.getenv("SDXL_MODEL_ID", "stabilityai/stable-diffusion-xl-base-1.0")
target = Path(os.getenv("SDXL_MODEL_DIR", "/workspace/models/sdxl-base-1.0")).expanduser()
target.mkdir(parents=True, exist_ok=True)

snapshot_download(
    repo_id=model_id,
    revision=os.getenv("HF_REVISION") or None,
    local_dir=str(target),
    token=os.getenv("HF_TOKEN") or None,
    allow_patterns=csv_env("HF_ALLOW_PATTERNS"),
    ignore_patterns=csv_env("HF_IGNORE_PATTERNS"),
)

print(f"Downloaded {model_id} to {target}")
PY

python agent-runpod/remote/write_runpod_config.py
