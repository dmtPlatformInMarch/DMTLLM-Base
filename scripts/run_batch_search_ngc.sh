#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${DMT_VENV_PATH:-${REPO_ROOT}/.venv}/bin/python"
CONFIG_PATH="${DMT_BATCH_CONFIG:-${REPO_ROOT}/configs/exp17_batch_512k_1m.json}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "error: use the existing NGC .venv or set DMT_VENV_PATH" >&2
    exit 1
fi
cd "${REPO_ROOT}"
if [[ $# -eq 0 || "$1" == --* ]]; then
    set -- run "$@"
fi
if [[ "$1" != "describe" && "$1" != "summarize" && " $* " != *" --help "* ]]; then
    "${PYTHON_BIN}" -m hparam_search doctor --require-ngc-torch --require-cuda
fi
exec "${PYTHON_BIN}" -u -m training.batch_search_cli --config "${CONFIG_PATH}" "$@"
