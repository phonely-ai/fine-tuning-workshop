"""GPU name and memory, through NVML when available, else nvidia-smi, else nothing."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass

GIB = 1024**3


@dataclass
class GpuInfo:
    """The first GPU's name and memory in GiB."""

    name: str
    total_gb: float
    used_gb: float


_nvml_ready: bool | None = None


def _nvml() -> GpuInfo | None:
    global _nvml_ready
    if _nvml_ready is False:
        return None
    try:
        import pynvml  # from the nvidia-ml-py package

        if not _nvml_ready:
            pynvml.nvmlInit()
            _nvml_ready = True
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(h)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        if isinstance(name, bytes):
            name = name.decode()
        return GpuInfo(str(name), round(mem.total / GIB, 2), round(mem.used / GIB, 2))
    except Exception:  # noqa: BLE001 - no driver, no library, no GPU: all mean "not available"
        _nvml_ready = False
        return None


def _nvidia_smi() -> GpuInfo | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        line = out.stdout.strip().splitlines()[0]
        name, total, used = (p.strip() for p in line.split(","))
        return GpuInfo(name, round(float(total) / 1024, 2), round(float(used) / 1024, 2))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def gpu_info() -> GpuInfo | None:
    """The first GPU's name and memory, or None if there is no usable GPU (e.g. a laptop)."""
    return _nvml() or _nvidia_smi()
