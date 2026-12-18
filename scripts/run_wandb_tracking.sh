#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${DMT_WANDB_PYTHON:-${REPO_ROOT}/.venv/bin/python}"
cd "${REPO_ROOT}"
exec "${PYTHON_BIN}" -u -m training.wandb_tracking "$@"
