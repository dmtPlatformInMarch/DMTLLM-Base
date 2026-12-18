#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
VENV_PATH="${DMT_VENV_PATH:-${REPO_ROOT}/.venv}"
PYTHON_BIN="${VENV_PATH}/bin/python"
CONFIG_PATH="${DMT_HPARAM_CONFIG:-${REPO_ROOT}/configs/exp01_mup_width_search.json}"
BASE_SHAPES="${DMT_BASE_SHAPES:-${REPO_ROOT}/hparam_search/artifacts/base_384_delta_768.bsh}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "error: ${PYTHON_BIN} does not exist" >&2
    echo "run scripts/setup_hparam_search_ngc.sh first" >&2
    exit 1
fi
if [[ $# -eq 0 ]]; then
    cat >&2 <<'EOF'
usage: scripts/run_hparam_search_ngc.sh --dataset-root data/corpora/packed/v1 [search options]

Example:
  scripts/run_hparam_search_ngc.sh \
    --dataset-root data/corpora/packed/v1 \
    --groups en en-edu ko zh ja code-python code-javascript
EOF
    exit 2
fi

cd "${REPO_ROOT}"
"${PYTHON_BIN}" -m hparam_search doctor --require-ngc-torch --require-cuda

if [[ ! -f "${BASE_SHAPES}" ]]; then
    "${PYTHON_BIN}" -m hparam_search \
        --config "${CONFIG_PATH}" \
        make-base-shapes \
        --output "${BASE_SHAPES}"
fi

exec "${PYTHON_BIN}" -m hparam_search \
    --config "${CONFIG_PATH}" \
    search \
    --base-shapes "${BASE_SHAPES}" \
    "$@"
