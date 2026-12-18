#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
# Keep an old EXP20 DMT_FINAL_CONFIG export from selecting the wrong run.
export DMT_FINAL_CONFIG="${DMT_EXP21_CONFIG:-${REPO_ROOT}/configs/exp21_pretraining_100b.json}"
exec bash "${SCRIPT_DIR}/run_pretraining_100b_ngc.sh" "$@"
