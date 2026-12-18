#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${DMT_VENV_PATH:-${REPO_ROOT}/.venv}/bin/python"
CONFIG_PATH="${DMT_TRAIN_CONFIG:-${REPO_ROOT}/configs/exp12_b200_pilot.json}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "error: ${PYTHON_BIN} does not exist; use scripts/setup_hparam_search_ngc.sh" >&2
    exit 1
fi
cd "${REPO_ROOT}"
if [[ " $* " != *" --help "* && " $* " != *" --describe "* ]]; then
    "${PYTHON_BIN}" -m hparam_search doctor --require-ngc-torch --require-cuda
fi
exec "${PYTHON_BIN}" -m training.profile_training --config "${CONFIG_PATH}" "$@"
