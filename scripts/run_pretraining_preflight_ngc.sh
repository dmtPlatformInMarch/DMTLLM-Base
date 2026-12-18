#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${DMT_VENV_PATH:-${REPO_ROOT}/.venv}/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "error: ${PYTHON_BIN} does not exist; use the project's NGC .venv" >&2
    exit 1
fi
cd "${REPO_ROOT}"
if [[ " $* " != *" --help "* && " ${1:-run} " != " describe " && \
      " ${1:-run} " != " audit " && " ${1:-run} " != " summarize " ]]; then
    "${PYTHON_BIN}" -m hparam_search doctor --require-ngc-torch --require-cuda
fi
exec "${PYTHON_BIN}" -u -m training.preflight "$@"
