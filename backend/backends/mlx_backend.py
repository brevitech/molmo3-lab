"""Apple Silicon MLX inference backend powered by mlx-vlm (>= 0.8.3)."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from backend.backends.base import CapabilityMatrix, InferenceBackend, InferMetrics, InferRequest
from backend.core.hardware import get_process_memory_mb
from backend.core.parsers import parse_mlx_decoded


class MLXBackend(InferenceBackend):
    backend_id = "mlx"

    def __init__(self) -> None:
        self._model: Any = None
        self._processor: Any = None
        self._model_id: str | None = None
        self._model_path: Path | None = None
        self._validated_caps = CapabilityMatrix(
            understand=True,
            point=True,
            segment=True,
            spatial_3d=True,
            video=True,
        )

    def capabilities(self) -> CapabilityMatrix:
        return self._validated_caps

    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def loaded_model_id(self) -> str | None:
        return self._model_id

    def load(self, model_path: Path, model_id: str) -> dict[str, Any]:
        import mlx.core as mx
        from mlx_vlm import load

        self.unload()
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        self._model, self._processor = load(str(model_path), trust_remote_code=False)
        self._model_id = model_id
        self._model_path = model_path
        load_ms = round((time.perf_counter() - t0) * 1000, 1)
        metal_mb = round(mx.get_peak_memory() / (1024**2), 1)
        return {
            "backend": self.backend_id,
            "model_id": model_id,
            "load_ms": load_ms,
            "peak_ram_mb": round(max(get_process_memory_mb(), metal_mb), 1),
        }

    def unload(self) -> None:
        self._model = None
        self._processor = None
        self._model_id = None
        self._model_path = None
        gc.collect()
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:
            pass

    def infer(self, req: InferRequest) -> dict[str, Any]:
        if not self.is_loaded():
            raise RuntimeError("MLX model is not loaded. Provision and load a model first.")

        import mlx.core as mx
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        pil_images: list[Image.Image] = []
        video_arg: list[dict[str, Any]] | None = None
        image_sizes: list[tuple[int, int]] = []
        video_meta: dict[str, Any] | None = None

        if req.mode == "video" and req.video_frames:
            frame_arrays = []
            timestamps = []
            for ts, fpath in req.video_frames:
                im = Image.open(fpath).convert("RGB")
                frame_arrays.append(np.asarray(im, dtype=np.uint8))
                timestamps.append(float(ts))
            h, w = frame_arrays[0].shape[:2]
            video_meta = {"size": (w, h), "timestamps": timestamps}
            image_sizes = [(w, h)]
            video_arg = [
                {
                    "frames": np.stack(frame_arrays, axis=0),
                    "timestamps": np.asarray(timestamps, dtype=np.float64),
                }
            ]
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "video"},
                        {"type": "text", "text": req.prompt},
                    ],
                }
            ]
            formatted_prompt = self._processor.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                tokenize=False,
            )
        else:
            for p in req.image_paths:
                im = Image.open(p).convert("RGB")
                pil_images.append(im)
                image_sizes.append(im.size)
            formatted_prompt = apply_chat_template(
                self._processor,
                self._model.config,
                req.prompt,
                num_images=len(pil_images),
            )

        # Fresh cache is required per multimodal prompt in mlx-vlm's Molmo3 port.
        cache = self._model.make_cache()
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        result = generate(
            self._model,
            self._processor,
            formatted_prompt,
            image=pil_images if pil_images else None,
            video=video_arg,
            prompt_cache=cache,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            verbose=False,
        )
        total_ms = round((time.perf_counter() - t0) * 1000, 1)

        grounding_list = self._model.grounding(cache)
        grounding = grounding_list[0] if grounding_list else None
        raw_text = getattr(result, "text", str(result))

        decoded = self._processor.decode_text(
            raw_text,
            grounding=grounding,
            images=None if video_meta else image_sizes,
            video=video_meta,
            mask_threshold=req.mask_threshold,
        )
        parsed = parse_mlx_decoded(decoded, raw_text, image_sizes=image_sizes)

        prompt_tokens = int(getattr(result, "prompt_tokens", 0) or 0)
        gen_tokens = int(getattr(result, "generation_tokens", 0) or 0)
        gen_tps = float(getattr(result, "generation_tps", 0.0) or 0.0)
        if gen_tps == 0.0 and gen_tokens > 0 and total_ms > 0:
            gen_tps = round(gen_tokens / (total_ms / 1000.0), 2)

        metal_peak_mb = round(mx.get_peak_memory() / (1024**2), 1)
        rss_mb = get_process_memory_mb()
        metrics = InferMetrics(
            encode_ms=0.0,
            total_ms=total_ms,
            prompt_tokens=prompt_tokens,
            generation_tokens=gen_tokens,
            decode_tok_s=round(gen_tps, 2),
            peak_ram_mb=round(max(rss_mb, metal_peak_mb), 1),
            backend=self.backend_id,
            device="Apple Metal (MLX)",
        )
        return {**parsed, "metrics": metrics.to_dict()}
