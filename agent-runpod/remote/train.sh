#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

if [[ -f .venv/bin/activate ]]; then
  source .venv/bin/activate
fi

config="${1:-agent-runpod/.generated/runpod_train.yaml}"
if [[ ! -f "$config" ]]; then
  python agent-runpod/remote/write_runpod_config.py
fi

sdxl-animate train --config "$config"
