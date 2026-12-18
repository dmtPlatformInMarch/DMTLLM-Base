#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${DMT_VENV_PATH:-${REPO_ROOT}/.venv}/bin/python"
CONFIG_PATH="${DMT_YARN_CONFIG:-${REPO_ROOT}/configs/exp21_pretraining_100b_yarn.json}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "error: use the existing NGC .venv or set DMT_VENV_PATH" >&2
    exit 1
fi
if [[ $# -eq 0 ]]; then
    echo "usage: bash scripts/run_pretraining_yarn_ngc.sh describe|migrate|restore-stage|check-model|profile-mixed|train|generate [options]" >&2
    exit 2
fi
cd "${REPO_ROOT}"
if [[ "$1" != "describe" && "$1" != "migrate" && "$1" != "restore-stage" && " $* " != *" --help "* ]]; then
    "${PYTHON_BIN}" -m hparam_search doctor --require-ngc-torch --require-cuda
fi
if [[ -n "${DMT_DYNAMO_RECOMPILE_LIMIT:-}" ]]; then
    if [[ ! "${DMT_DYNAMO_RECOMPILE_LIMIT}" =~ ^[1-9][0-9]*$ ]]; then
        echo "error: DMT_DYNAMO_RECOMPILE_LIMIT must be a positive integer" >&2
        exit 2
    fi
    exec "${PYTHON_BIN}" -u -c '
import os
import torch._dynamo.config as dynamo_config

limit = int(os.environ["DMT_DYNAMO_RECOMPILE_LIMIT"])
dynamo_config.recompile_limit = limit
print(f"TorchDynamo recompile_limit={limit}", flush=True)
from training.yarn_main import main
raise SystemExit(main())
' --config "${CONFIG_PATH}" "$@"
fi
exec "${PYTHON_BIN}" -u -m training.yarn_main --config "${CONFIG_PATH}" "$@"
