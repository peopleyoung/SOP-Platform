from __future__ import annotations

import importlib.metadata
import platform
import shutil
import sys
from pathlib import Path
from typing import Any


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_preflight(project_root: str | Path, requested_device: str) -> tuple[dict[str, Any], bool]:
    root = Path(project_root).resolve()
    disk = shutil.disk_usage(root)
    package_versions = {
        name: _package_version(name)
        for name in ("numpy", "opencv-python-headless", "torch", "torchvision", "pytest")
    }

    cuda_available = False
    cuda_version = None
    cuda_devices = 0
    cuda_error = None
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        cuda_version = torch.version.cuda
        cuda_devices = int(torch.cuda.device_count())
    except Exception as exc:  # Environment diagnostics must report import/driver failures.
        cuda_error = f"{type(exc).__name__}: {exc}"

    ok = requested_device == "cpu" or cuda_available
    result = {
        "ok": ok,
        "requested_device": requested_device,
        "project_root": str(root),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions,
        "storage": {
            "total_bytes": disk.total,
            "free_bytes": disk.free,
        },
        "cuda": {
            "available": cuda_available,
            "version": cuda_version,
            "device_count": cuda_devices,
            "error": cuda_error,
        },
    }
    if requested_device == "cuda" and not cuda_available:
        result["failure"] = "CUDA was requested but no usable CUDA device is available"
    return result, ok

