"""Metric monocular depth estimation and 3D object-to-object distance sidecar via ONNX Runtime."""

from __future__ import annotations

import base64
import io
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
INPUT_SIZE = 518
GRID_SIZE = 96


def depth_to_colormap_png(depth_hw: np.ndarray, alpha: int = 175) -> str:
    """Render a perceptual TURBO colormap PNG data URL (near=warm, far=cool)."""
    d_min = float(np.min(depth_hw))
    d_max = float(np.max(depth_hw))
    span = max(d_max - d_min, 1e-5)
    # Invert so close objects glow warm red/orange and distant surfaces cool blue
    norm = np.clip(1.0 - (depth_hw - d_min) / span, 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
    rgba[:, :, 3] = alpha
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def sample_depth_m(depth_hw: np.ndarray, x_norm: float, y_norm: float, radius_px: int = 6) -> float:
    """Sample robust median metric depth (meters) around a normalized coordinate."""
    h, w = depth_hw.shape
    cx = int(np.clip(round(x_norm * (w - 1)), 0, w - 1))
    cy = int(np.clip(round(y_norm * (h - 1)), 0, h - 1))
    x0, x1 = max(0, cx - radius_px), min(w, cx + radius_px + 1)
    y0, y1 = max(0, cy - radius_px), min(h, cy + radius_px + 1)
    patch = depth_hw[y0:y1, x0:x1]
    return float(np.median(patch))


def unproject_3d(
    x_norm: float,
    y_norm: float,
    depth_m: float,
    width: int,
    height: int,
    hfov_deg: float = 60.0,
    vfov_deg: float | None = None,
) -> tuple[float, float, float]:
    """Unproject normalized 2D coordinates + metric depth into camera-frame 3D (meters)."""
    hfov_rad = math.radians(max(10.0, min(170.0, hfov_deg)))
    fx = (width / 2.0) / math.tan(hfov_rad / 2.0)
    if vfov_deg is not None and 10.0 <= vfov_deg <= 170.0:
        fy = (height / 2.0) / math.tan(math.radians(vfov_deg) / 2.0)
    else:
        fy = fx
    u = x_norm * width
    v = y_norm * height
    cx = width / 2.0
    cy = height / 2.0
    x = (u - cx) * depth_m / fx
    y = (v - cy) * depth_m / fy
    return (x, y, depth_m)


def measure_3d_distance(
    depth_hw: np.ndarray,
    x1_norm: float,
    y1_norm: float,
    x2_norm: float,
    y2_norm: float,
    hfov_deg: float = 60.0,
    vfov_deg: float | None = None,
) -> dict[str, Any]:
    """Compute estimated 3D Euclidean distance between two normalized points."""
    h, w = depth_hw.shape
    z1 = sample_depth_m(depth_hw, x1_norm, y1_norm)
    z2 = sample_depth_m(depth_hw, x2_norm, y2_norm)
    p1 = unproject_3d(x1_norm, y1_norm, z1, w, h, hfov_deg=hfov_deg, vfov_deg=vfov_deg)
    p2 = unproject_3d(x2_norm, y2_norm, z2, w, h, hfov_deg=hfov_deg, vfov_deg=vfov_deg)
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dz = p2[2] - p1[2]
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    if vfov_deg is None:
        hfov_rad = math.radians(max(10.0, min(170.0, hfov_deg)))
        fx = (w / 2.0) / math.tan(hfov_rad / 2.0)
        vfov_deg = math.degrees(2.0 * math.atan((h / 2.0) / fx))
    return {
        "distance_m": round(dist, 3),
        "dx_m": round(dx, 3),
        "dy_m": round(dy, 3),
        "dz_m": round(dz, 3),
        "z1_m": round(z1, 3),
        "z2_m": round(z2, 3),
        "p1_3d": [round(v, 3) for v in p1],
        "p2_3d": [round(v, 3) for v in p2],
        "hfov_deg": round(hfov_deg, 1),
        "vfov_deg": round(vfov_deg, 1),
    }


class DepthEngine:
    """Sidecar ONNX Runtime metric depth estimator."""

    def __init__(self) -> None:
        self._sess: ort.InferenceSession | None = None
        self._model_id: str | None = None
        self._providers: list[str] = []

    def is_loaded(self) -> bool:
        return self._sess is not None

    def loaded_model_id(self) -> str | None:
        return self._model_id

    def load(self, model_dir: Path, model_id: str = "depth-indoor-small") -> dict[str, Any]:
        onnx_path = model_dir / "model.onnx"
        if not onnx_path.is_file():
            raise FileNotFoundError(f"Missing ONNX model at {onnx_path}")

        available = ort.get_available_providers()
        # Prefer CUDA on discrete NVIDIA GPUs; skip CoreML due to 80-partition slowdown on ViT-DPT
        preferred = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        if not preferred:
            preferred = ["CPUExecutionProvider"]

        t0 = time.perf_counter()
        self._sess = ort.InferenceSession(str(onnx_path), providers=preferred)
        self._model_id = model_id
        self._providers = self._sess.get_providers()
        return {
            "model_id": model_id,
            "providers": self._providers,
            "load_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def unload(self) -> None:
        self._sess = None
        self._model_id = None
        self._providers = []

    def predict_raw(self, image_path: Path) -> tuple[np.ndarray, float]:
        """Run metric depth inference and return (depth_hw_float32, infer_ms)."""
        if self._sess is None:
            raise RuntimeError("Depth model is not loaded. Download and load depth-indoor-small first.")

        im = Image.open(image_path).convert("RGB")
        orig_w, orig_h = im.size
        resized = im.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        nchw = arr.transpose(2, 0, 1)[None, ...]
        normed = (nchw - IMAGENET_MEAN) / IMAGENET_STD

        t0 = time.perf_counter()
        pred = self._sess.run(None, {"pixel_values": normed})[0]
        infer_ms = round((time.perf_counter() - t0) * 1000, 1)

        depth_518 = np.squeeze(pred).astype(np.float32)
        depth_hw = cv2.resize(depth_518, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        depth_hw = np.clip(depth_hw, 0.01, 20.0)
        return depth_hw, infer_ms

    def predict_payload(
        self,
        image_path: Path,
        precomputed: tuple[np.ndarray, float] | None = None,
    ) -> dict[str, Any]:
        """Predict metric depth map + heatmap overlay + compact hover lookup grid."""
        depth_hw, infer_ms = precomputed if precomputed is not None else self.predict_raw(image_path)
        h, w = depth_hw.shape
        grid = cv2.resize(depth_hw, (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_AREA)
        return {
            "width": w,
            "height": h,
            "min_m": round(float(np.min(depth_hw)), 3),
            "max_m": round(float(np.max(depth_hw)), 3),
            "heatmap_data_url": depth_to_colormap_png(depth_hw),
            "grid_w": GRID_SIZE,
            "grid_h": GRID_SIZE,
            "grid_m": [round(float(v), 3) for v in grid.reshape(-1)],
            "depth_ms": infer_ms,
            "provider": self._providers[0] if self._providers else "CPUExecutionProvider",
        }
