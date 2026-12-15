"""Cross-platform GGUF inference adapter wrapping patched llama-mtmd-cli."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from backend.backends.base import CapabilityMatrix, InferenceBackend, InferMetrics, InferRequest
from backend.config import PROJECT_ROOT
from backend.core.hardware import detect_hardware, get_process_memory_mb
from backend.core.parsers import MASK_PALETTE, mask_to_rgba_base64

PICK_RE = re.compile(r"GROUNDING picks:\s*(.+)")
ENCODE_MS_RE = re.compile(r"mtmd batch encoding done in (\d+)\s*ms")


def find_llama_mtmd_cli() -> Path | None:
    env_bin = os.environ.get("MOLMO3_LLAMA_MTMD_CLI")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)

    local_candidates = (
        PROJECT_ROOT / "llama.cpp-molmo3" / "build" / "bin" / "llama-mtmd-cli",
        PROJECT_ROOT / "llama.cpp-molmo3" / "build" / "bin" / "llama-mtmd-cli.exe",
        PROJECT_ROOT / "llama.cpp-molmo3" / "build" / "bin" / "Release" / "llama-mtmd-cli.exe",
    )
    for cand in local_candidates:
        if cand.is_file():
            return cand

    found = shutil.which("llama-mtmd-cli")
    if found:
        return Path(found)
    return None


class LlamaCppBackend(InferenceBackend):
    backend_id = "llamacpp"

    def __init__(self) -> None:
        self._model_id: str | None = None
        self._model_path: Path | None = None
        self._text_gguf: Path | None = None
        self._mmproj_gguf: Path | None = None
        self._cli_path: Path | None = None

    def capabilities(self) -> CapabilityMatrix:
        return CapabilityMatrix(
            understand=True,
            point=True,
            segment=True,
            spatial_3d=True,
            video=True,
        )

    def is_loaded(self) -> bool:
        return self._text_gguf is not None and self._mmproj_gguf is not None and self._cli_path is not None

    def loaded_model_id(self) -> str | None:
        return self._model_id

    def load(self, model_path: Path, model_id: str) -> dict[str, Any]:
        cli = find_llama_mtmd_cli()
        if not cli:
            raise RuntimeError(
                "Patched llama-mtmd-cli not found. Set MOLMO3_LLAMA_MTMD_CLI or build via scripts/build_llamacpp.sh."
            )
        text_gguf = model_path / "molmo3-4b-text-Q4_K_M.gguf"
        mmproj_gguf = model_path / "molmo3-4b-mmproj-f16.gguf"
        if not text_gguf.is_file() or not mmproj_gguf.is_file():
            raise FileNotFoundError(f"Missing GGUF files in {model_path}")

        self._cli_path = cli
        self._model_path = model_path
        self._model_id = model_id
        self._text_gguf = text_gguf
        self._mmproj_gguf = mmproj_gguf
        return {
            "backend": self.backend_id,
            "model_id": model_id,
            "cli_path": str(cli),
            "peak_ram_mb": get_process_memory_mb(),
        }

    def unload(self) -> None:
        self._model_id = None
        self._model_path = None
        self._text_gguf = None
        self._mmproj_gguf = None

    def infer(self, req: InferRequest) -> dict[str, Any]:
        if not self.is_loaded():
            raise RuntimeError("llama.cpp backend is not configured/loaded.")

        hw = detect_hardware()
        ngl = "99" if (hw.metal_available or hw.cuda_available or hw.vulkan_available) else "0"
        threads = str(max(2, min(8, hw.cpu_cores_physical or hw.cpu_cores_logical)))

        env = os.environ.copy()
        if req.mode in ("point", "segment", "spatial_3d", "video"):
            env["MTMD_GROUNDING"] = "1"

        with tempfile.TemporaryDirectory() as tmpdir:
            mask_path = Path(tmpdir) / "mask.pgm"
            if req.mode == "segment":
                env["MTMD_MASK_OUT"] = str(mask_path)

            cmd = [
                str(self._cli_path),
                "-m",
                str(self._text_gguf),
                "--mmproj",
                str(self._mmproj_gguf),
                "--no-mmproj-offload",
                "-ngl",
                ngl,
                "-c",
                "4096",
                "-t",
                threads,
                "-n",
                str(req.max_tokens),
                "--temp",
                str(req.temperature),
            ]
            if req.mode == "video" and req.video_frames:
                env["MTMD_MOLMO3_VIDEO"] = "1"
                tags = []
                for ts, fpath in req.video_frames:
                    cmd.extend(["--image", str(fpath)])
                    tags.append(f"{ts:.1f} <__media__>")
                prompt = f"<frame_start>{' '.join(tags)}<frame_end>{req.prompt}"
            else:
                for p in req.image_paths:
                    cmd.extend(["--image", str(p)])
                prompt = req.prompt
            cmd.extend(["-p", prompt])

            t0 = time.perf_counter()
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            total_ms = round((time.perf_counter() - t0) * 1000, 1)
            if proc.returncode != 0:
                raise RuntimeError(f"llama-mtmd-cli failed ({proc.returncode}): {proc.stderr[-600:]}")

            encode_ms = 0.0
            m_enc = ENCODE_MS_RE.search(proc.stderr)
            if m_enc:
                encode_ms = float(m_enc.group(1))

            masks = []
            if mask_path.is_file():
                mask_img = np.asarray(Image.open(mask_path).convert("L")) > 127
                masks.append(
                    {
                        "mm_ix": 0,
                        "label": req.prompt,
                        "size": [int(mask_img.shape[0]), int(mask_img.shape[1])],
                        "area_px": int(mask_img.sum()),
                        "png_data_url": mask_to_rgba_base64(mask_img, MASK_PALETTE[0]),
                    }
                )

            raw_text = proc.stdout.strip()
            clean = re.sub(r"<[^>]+>", "", raw_text).strip() or raw_text
            metrics = InferMetrics(
                encode_ms=encode_ms,
                total_ms=total_ms,
                peak_ram_mb=get_process_memory_mb(),
                backend=self.backend_id,
                device="Metal/GPU + CPU mmproj" if ngl != "0" else "CPU",
            )
            return {
                "text": raw_text,
                "display_text": clean,
                "raw_text": raw_text,
                "points": [],
                "masks": masks,
                "points_3d": [],
                "normals": [],
                "boxes_3d": [],
                "camera": [],
                "video_tracks": [],
                "metrics": metrics.to_dict(),
            }
