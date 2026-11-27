"""Run metadata stored with every trace."""

from __future__ import annotations

import datetime as dt
import os
import platform
import subprocess
from pathlib import Path
from typing import Any


def repo_git_sha(path: Path | None = None) -> str | None:
    """HEAD commit of this repository, or ``None`` outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path or Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def driver_version() -> str | None:
    """NVIDIA driver version via ``nvidia-smi``, if available."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip().splitlines()[0] if out.stdout.strip() else None


def collect_metadata(
    torch_module: Any, workload_config: dict[str, Any] | None = None, device: int = 0
) -> dict[str, Any]:
    """Collect everything needed to interpret a trace later.

    ``torch_module`` is injected so tests can pass a mock.
    """
    t = torch_module
    cuda_ok = bool(t.cuda.is_available())
    props = t.cuda.get_device_properties(device) if cuda_ok else None
    return {
        "torch_version": str(t.__version__),
        "torch_git_version": getattr(t.version, "git_version", None),
        "cuda_version": getattr(t.version, "cuda", None),
        "driver_version": driver_version(),
        "gpu_name": getattr(props, "name", None),
        "gpu_total_memory": int(getattr(props, "total_memory", 0)) if props else None,
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
        "PYTORCH_ALLOC_CONF": os.environ.get("PYTORCH_ALLOC_CONF", ""),
        "alloc_conf": os.environ.get("PYTORCH_ALLOC_CONF") or os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
        "rank": int(os.environ.get("RANK", "0")),
        "local_rank": int(os.environ.get("LOCAL_RANK", "0")),
        "workload_config": workload_config or {},
        "repo_git_sha": repo_git_sha(),
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "hostname": platform.node(),
        "python": platform.python_version(),
        "device": device,
    }
