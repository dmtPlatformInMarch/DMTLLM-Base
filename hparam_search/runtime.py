"""Runtime diagnostics for the NGC μP search environment."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import sys
from pathlib import Path
from typing import Any


REQUIRED_MODULES = (
    "numpy",
    "pandas",
    "seaborn",
    "tqdm",
    "yaml",
    "mup",
    "mup.coord_check",
)


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def inspect_runtime(
    *,
    require_ngc_torch: bool = False,
    require_cuda: bool = False,
) -> dict[str, Any]:
    """Import search dependencies and reject an accidentally shadowed NGC Torch."""

    try:
        torch = importlib.import_module("torch")
    except ImportError as error:
        raise RuntimeError("PyTorch is not importable from this Python environment") from error

    import_failures: dict[str, str] = {}
    for module_name in REQUIRED_MODULES:
        try:
            importlib.import_module(module_name)
        except Exception as error:
            import_failures[module_name] = f"{type(error).__name__}: {error}"
    if import_failures:
        raise RuntimeError(
            "hparam-search dependency imports failed: "
            + json.dumps(import_failures, ensure_ascii=False)
        )

    torch_file = Path(torch.__file__).resolve()
    environment_prefix = Path(sys.prefix).resolve()
    base_prefix = Path(sys.base_prefix).resolve()
    is_virtual_environment = environment_prefix != base_prefix
    torch_is_local_to_environment = _is_relative_to(torch_file, environment_prefix)
    torch_version = str(torch.__version__)
    if require_ngc_torch:
        if ".nv" not in torch_version:
            raise RuntimeError(
                "NGC Torch was required, but the imported version is "
                f"{torch_version!r}"
            )
        if is_virtual_environment and torch_is_local_to_environment:
            raise RuntimeError(
                "the virtual environment contains its own Torch and shadows the "
                f"NGC system build: {torch_file}"
            )

    cuda_available = bool(torch.cuda.is_available())
    if require_cuda and not cuda_available:
        raise RuntimeError("CUDA was required, but torch.cuda.is_available() is false")

    try:
        mup_version = importlib.metadata.version("mup")
    except importlib.metadata.PackageNotFoundError:
        mup_version = "unknown"

    return {
        "python": {
            "executable": sys.executable,
            "version": sys.version.split()[0],
            "prefix": str(environment_prefix),
            "base_prefix": str(base_prefix),
            "virtual_environment": is_virtual_environment,
        },
        "torch": {
            "version": torch_version,
            "path": str(torch_file),
            "local_to_environment": torch_is_local_to_environment,
            "cuda_version": torch.version.cuda,
            "cuda_available": cuda_available,
            "device_count": int(torch.cuda.device_count()) if cuda_available else 0,
        },
        "mup": {
            "version": mup_version,
            "path": str(Path(importlib.import_module("mup").__file__).resolve()),
        },
    }


def print_runtime_report(
    *,
    require_ngc_torch: bool = False,
    require_cuda: bool = False,
) -> None:
    report = inspect_runtime(
        require_ngc_torch=require_ngc_torch,
        require_cuda=require_cuda,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
