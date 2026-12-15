"""Abstract InferenceBackend contract shared across MLX and llama.cpp engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CapabilityMatrix:
    understand: bool = True
    point: bool = False
    segment: bool = False
    spatial_3d: bool = False
    video: bool = False

    def to_dict(self) -> dict[str, bool]:
        return asdict(self)


@dataclass
class InferMetrics:
    encode_ms: float = 0.0
    total_ms: float = 0.0
    prompt_tokens: int = 0
    generation_tokens: int = 0
    decode_tok_s: float = 0.0
    peak_ram_mb: float = 0.0
    backend: str = ""
    device: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InferRequest:
    mode: str  # understand | point | segment | spatial_3d | video
    prompt: str
    image_paths: list[Path] = field(default_factory=list)
    video_frames: list[tuple[float, Path]] = field(default_factory=list)
    max_tokens: int = 256
    temperature: float = 0.0
    mask_threshold: float = 0.5


class InferenceBackend(ABC):
    """Backend-agnostic interface for Molmo3 execution engines."""

    backend_id: str = "base"

    @abstractmethod
    def capabilities(self) -> CapabilityMatrix:
        """Declare which capabilities are validated and supported on this backend."""

    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True if the model weights are currently resident in memory."""

    @abstractmethod
    def loaded_model_id(self) -> str | None:
        """Return the currently loaded model profile ID, or None."""

    @abstractmethod
    def load(self, model_path: Path, model_id: str) -> dict[str, Any]:
        """Load model weights from a local directory."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights and free device/host memory."""

    @abstractmethod
    def infer(self, req: InferRequest) -> dict[str, Any]:
        """Run single/multi-image or video-frame inference and return normalized output."""
