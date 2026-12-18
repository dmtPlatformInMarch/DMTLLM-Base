#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
VENV_PATH="${DMT_VENV_PATH:-${REPO_ROOT}/.venv}"
VENV_PROMPT="${DMT_VENV_PROMPT:-dmt-llm-pt}"
NGC_PYTHON="${NGC_PYTHON:-$(command -v python3)}"
PROTECTED_PACKAGES="${REPO_ROOT}/hparam_search/ngc-protected.txt"
NGC_CONSTRAINTS="/etc/pip/constraint.txt"

if ! command -v uv >/dev/null 2>&1; then
    echo "error: uv is not available on PATH" >&2
    exit 1
fi

"${NGC_PYTHON}" - <<'PY'
import sys
import torch

if ".nv" not in torch.__version__:
    raise SystemExit(
        "error: NGC_PYTHON does not import an NVIDIA .nv Torch build: "
        f"{torch.__version__} from {torch.__file__}"
    )
print(f"base python: {sys.executable}")
print(f"NGC torch  : {torch.__version__} ({torch.__file__})")
PY

if [[ ! -f "${VENV_PATH}/pyvenv.cfg" ]]; then
    uv venv \
        --python "${NGC_PYTHON}" \
        --system-site-packages \
        --prompt "${VENV_PROMPT}" \
        "${VENV_PATH}"
elif ! grep -Eq '^include-system-site-packages = true$' "${VENV_PATH}/pyvenv.cfg"; then
    echo "error: ${VENV_PATH} does not enable system-site-packages" >&2
    echo "remove that environment or choose another DMT_VENV_PATH" >&2
    exit 1
fi

VENV_PYTHON="${VENV_PATH}/bin/python"

"${VENV_PYTHON}" - <<'PY'
import sys
from pathlib import Path

import torch

torch_path = Path(torch.__file__).resolve()
environment = Path(sys.prefix).resolve()
try:
    torch_path.relative_to(environment)
except ValueError:
    pass
else:
    raise SystemExit(
        "error: the virtual environment already contains a local Torch that "
        f"shadows NGC: {torch_path}"
    )
if ".nv" not in torch.__version__:
    raise SystemExit(
        "error: the virtual environment does not inherit NGC Torch: "
        f"{torch.__version__} from {torch_path}"
    )
PY

# mup declares torch and torchvision as dependencies. Installing it without
# dependency resolution preserves the CUDA-matched packages supplied by NGC.
uv pip install \
    --python "${VENV_PYTHON}" \
    --no-deps \
    'mup==1.0.0'

missing_packages="$("${VENV_PYTHON}" - <<'PY'
import importlib

modules = {
    "numpy": "numpy",
    "pandas": "pandas",
    "seaborn": "seaborn",
    "tqdm": "tqdm",
    "yaml": "PyYAML",
}
missing = []
for module, package in modules.items():
    try:
        importlib.import_module(module)
    except Exception:
        missing.append(package)
print(" ".join(missing))
PY
)"

if [[ -n "${missing_packages}" ]]; then
    install_args=(
        --python "${VENV_PYTHON}"
        --excludes "${PROTECTED_PACKAGES}"
    )
    if [[ -f "${NGC_CONSTRAINTS}" ]]; then
        install_args+=(--constraints "${NGC_CONSTRAINTS}")
    fi
    # The values in missing_packages come from the fixed module map above.
    read -r -a missing_array <<< "${missing_packages}"
    uv pip install "${install_args[@]}" "${missing_array[@]}"
fi

cd "${REPO_ROOT}"
"${VENV_PYTHON}" -m hparam_search doctor --require-ngc-torch

cat <<EOF

NGC hparam-search environment is ready.
Activate it with:
  source "${VENV_PATH}/bin/activate"

Check GPU access inside an allocated GPU job with:
  python -m hparam_search doctor --require-ngc-torch --require-cuda
EOF
