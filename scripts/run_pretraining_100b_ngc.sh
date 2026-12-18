#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${DMT_VENV_PATH:-${REPO_ROOT}/.venv}/bin/python"
CONFIG_PATH="${DMT_FINAL_CONFIG:-${REPO_ROOT}/configs/exp20_pretraining_100b.json}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "error: use the existing NGC .venv or set DMT_VENV_PATH" >&2
    exit 1
fi
if [[ $# -eq 0 ]]; then
    echo "usage: bash scripts/run_pretraining_100b_ngc.sh describe|prepare|check-model|profile-mixed|review|train|generate [options]" >&2
    exit 2
fi
cd "${REPO_ROOT}"
if [[ "$1" != describe && "$1" != prepare && "$1" != review && " $* " != *" --help "* ]]; then
    "${PYTHON_BIN}" -m hparam_search doctor --require-ngc-torch --require-cuda
fi
exec "${PYTHON_BIN}" -u -m training.final_main --config "${CONFIG_PATH}" "$@"
