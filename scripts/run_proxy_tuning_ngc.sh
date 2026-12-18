#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${DMT_VENV_PATH:-${REPO_ROOT}/.venv}/bin/python"
CONFIG_PATH="${DMT_PROXY_CONFIG:-${REPO_ROOT}/configs/exp18_proxy_1m_lr.json}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "error: ${PYTHON_BIN} does not exist; select the existing NGC environment with DMT_VENV_PATH" >&2
    exit 1
fi
cd "${REPO_ROOT}"
if [[ $# -eq 0 || "$1" == --* && "$1" != --help ]]; then
    set -- run "$@"
fi
if [[ "$1" == run ]]; then
    "${PYTHON_BIN}" -m hparam_search doctor --require-ngc-torch --require-cuda
fi
exec "${PYTHON_BIN}" -m hparam_search.proxy_tuning --config "${CONFIG_PATH}" "$@"
