"""Cross-platform hardware, accelerator, and runtime detection."""

from __future__ import annotations

import importlib.util
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass

import psutil


@dataclass
class HardwareInfo:
    os_name: str
    os_version: str
    arch: str
    cpu_cores_logical: int
    cpu_cores_physical: int | None
    ram_total_gb: float
    ram_available_gb: float
    apple_silicon: bool
    metal_available: bool
    cuda_available: bool
    cuda_gpu_name: str | None
    vulkan_available: bool
    ffmpeg_available: bool
    mlx_vlm_installed: bool
    recommended_backend: str
    recommended_model_id: str


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _detect_cuda() -> tuple[bool, str | None]:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return False, None
    try:
        out = subprocess.check_output(
            [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        first_gpu = out.splitlines()[0].strip() if out else None
        return bool(first_gpu), first_gpu
    except Exception:
        return False, None


def _detect_vulkan() -> bool:
    return shutil.which("vulkaninfo") is not None


def detect_hardware() -> HardwareInfo:
    os_name = platform.system()
    arch = platform.machine().lower()
    vm = psutil.virtual_memory()
    ram_total_gb = round(vm.total / (1024**3), 2)
    ram_available_gb = round(vm.available / (1024**3), 2)

    apple_silicon = os_name == "Darwin" and arch in ("arm64", "aarch64")
    metal_available = apple_silicon
    cuda_available, cuda_gpu_name = _detect_cuda()
    vulkan_available = _detect_vulkan()
    ffmpeg_available = shutil.which("ffmpeg") is not None
    mlx_vlm_installed = _has_module("mlx_vlm")

    if apple_silicon and mlx_vlm_installed:
        recommended_backend = "mlx"
        recommended_model_id = "mlx-4bit"
    else:
        recommended_backend = "llamacpp"
        recommended_model_id = "gguf-q4km"

    return HardwareInfo(
        os_name=os_name,
        os_version=platform.release(),
        arch=arch,
        cpu_cores_logical=psutil.cpu_count(logical=True) or 1,
        cpu_cores_physical=psutil.cpu_count(logical=False),
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_available_gb,
        apple_silicon=apple_silicon,
        metal_available=metal_available,
        cuda_available=cuda_available,
        cuda_gpu_name=cuda_gpu_name,
        vulkan_available=vulkan_available,
        ffmpeg_available=ffmpeg_available,
        mlx_vlm_installed=mlx_vlm_installed,
        recommended_backend=recommended_backend,
        recommended_model_id=recommended_model_id,
    )


def get_process_memory_mb() -> float:
    """Return current process RSS memory in MiB."""
    proc = psutil.Process()
    return round(proc.memory_info().rss / (1024**2), 1)


def hardware_dict() -> dict:
    return asdict(detect_hardware())
