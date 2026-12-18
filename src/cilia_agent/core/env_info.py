"""Environment / provenance capture for run manifests (no host names or paths in clear text)."""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import platform
import socket
import subprocess
from pathlib import Path
from typing import Any


def _ver(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def git_state(repo: Path | None = None) -> dict[str, Any]:
    cwd = str(repo) if repo else None
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True, check=True
        )
        return {"git_sha": sha.stdout.strip(), "git_dirty": bool(dirty.stdout.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"git_sha": None, "git_dirty": None}


def env_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "host_id": hashlib.sha256(socket.gethostname().encode()).hexdigest()[:8],
        "packages": {
            p: _ver(p) for p in ("torch", "torchvision", "ultralytics", "optuna", "pydantic", "httpx")
        },
    }
    try:  # torch is optional (mock runs work without it)
        import torch

        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_capability"] = list(torch.cuda.get_device_capability(0))
            info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
            info["cuda_version"] = torch.version.cuda
        info["mps_available"] = bool(
            getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        )
    except ImportError:
        pass
    info.update(git_state())
    return info
