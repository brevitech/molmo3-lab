"""Configuration and model catalog for MOLMO3 LAB."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("MOLMO3_LAB_MODELS_DIR", PROJECT_ROOT / "models"))
FRONTEND_DIST_DIR = Path(os.environ.get("MOLMO3_LAB_FRONTEND_DIST", PROJECT_ROOT / "frontend" / "dist"))

DEFAULT_HOST = os.environ.get("MOLMO3_LAB_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("MOLMO3_LAB_PORT", "7860"))


@dataclass(frozen=True)
class ModelProfile:
    """Metadata describing a supported Molmo3 or sidecar distribution."""

    id: str
    repo_id: str
    backend: str
    display_name: str
    quantization: str
    approx_size_gb: float
    min_ram_gb: int
    local_subdir: str
    required_files: tuple[str, ...] = ()
    checksum_file: str = "SHA256SUMS.txt"
    expected_sha256: dict[str, str] = field(default_factory=dict)


MODEL_CATALOG: dict[str, ModelProfile] = {
    "mlx-4bit": ModelProfile(
        id="mlx-4bit",
        repo_id="brevitech/molmo3-4b-mlx-4bit",
        backend="mlx",
        display_name="Molmo3-4B MLX 4-bit (Apple Silicon)",
        quantization="4-bit decoder / BF16 vision & grounding",
        approx_size_gb=3.98,
        min_ram_gb=8,
        local_subdir="molmo3-4b-mlx-4bit",
        required_files=("config.json", "model.safetensors", "tokenizer.json"),
    ),
    "gguf-q4km": ModelProfile(
        id="gguf-q4km",
        repo_id="brevitech/molmo3-4b-gguf",
        backend="llamacpp",
        display_name="Molmo3-4B Q4_K_M GGUF (CPU & GPU)",
        quantization="Q4_K_M text / F16 mmproj & grounding",
        approx_size_gb=3.66,
        min_ram_gb=8,
        local_subdir="molmo3-4b-gguf",
        required_files=("molmo3-4b-text-Q4_K_M.gguf", "molmo3-4b-mmproj-f16.gguf"),
    ),
    "depth-indoor-small": ModelProfile(
        id="depth-indoor-small",
        repo_id="77ukhtar/depth-anything-v2-metric-onnx",
        backend="onnx_depth",
        display_name="Depth Anything V2 Metric Indoor Small (ONNX)",
        quantization="FP32 ONNX (Hypersim 0-20m metric depth)",
        approx_size_gb=0.10,
        min_ram_gb=1,
        local_subdir="depth-anything-v2-metric-indoor-small-onnx",
        required_files=("model.onnx",),
        expected_sha256={
            "model.onnx": "badcaa28c923da4b0bfaa370ed709acfa00e9f743d295d5443e2149a383413c9",
        },
    ),
}
