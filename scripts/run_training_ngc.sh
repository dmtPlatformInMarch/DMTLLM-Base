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
if [[ $# -eq 0 ]]; then
    echo "usage: bash scripts/run_training_ngc.sh describe|check-model|train [options]" >&2
    exit 2
fi
cd "${REPO_ROOT}"
if [[ "$1" != "describe" ]]; then
    "${PYTHON_BIN}" -m hparam_search doctor --require-ngc-torch --require-cuda
fi
if [[ "$1" == "train" ]]; then
    "${PYTHON_BIN}" - "${CONFIG_PATH}" <<'PY'
import sys
from pathlib import Path
from hparam_search.config import SearchConfig
from hparam_search.mup_utils import write_base_shapes
from training.config import TrainingConfig

config = TrainingConfig.from_json(Path(sys.argv[1]))
if not Path(config.base_shapes).is_file():
    family = SearchConfig.from_json(Path(config.model_config)).family
    print(f"base shapes saved to: {write_base_shapes(family, Path(config.base_shapes))}")
PY
fi
exec "${PYTHON_BIN}" -m training --config "${CONFIG_PATH}" "$@"
