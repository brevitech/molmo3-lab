"""FastAPI application for MOLMO3 LAB – Local Visual Intelligence."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.backends.base import InferenceBackend, InferRequest
from backend.backends.llamacpp_backend import LlamaCppBackend
from backend.backends.mlx_backend import MLXBackend
from backend.config import DEFAULT_HOST, DEFAULT_PORT, FRONTEND_DIST_DIR, MODEL_CATALOG
from backend.core.hardware import detect_hardware, hardware_dict
from backend.core.model_manager import ModelManager
from backend.core.video import extract_video_frames

logger = logging.getLogger("molmo3_lab")

model_manager = ModelManager()

BACKENDS: dict[str, InferenceBackend] = {
    "mlx": MLXBackend(),
    "llamacpp": LlamaCppBackend(),
}
_active_backend_id: str | None = None
_infer_lock = threading.Lock()


def _try_autoload_default_model() -> None:
    """Auto-load the locally provisioned recommended model on server startup."""
    global _active_backend_id
    if os.environ.get("MOLMO3_LAB_AUTOLOAD", "1") == "0":
        return

    hw = detect_hardware()
    candidates = [hw.recommended_model_id] + [mid for mid in MODEL_CATALOG if mid != hw.recommended_model_id]
    for model_id in candidates:
        status = model_manager.get_status(model_id)
        if not status.downloaded:
            continue
        prof = model_manager.get_profile(model_id)
        if prof.backend == "mlx" and not hw.mlx_vlm_installed:
            continue
        backend = BACKENDS[prof.backend]
        with _infer_lock:
            try:
                backend.load(Path(status.local_dir), model_id)
                _active_backend_id = prof.backend
                logger.info("Auto-loaded model '%s' on backend '%s'.", model_id, prof.backend)
                return
            except Exception as exc:
                logger.warning("Skipping auto-load for '%s': %s", model_id, exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _try_autoload_default_model()
    yield


app = FastAPI(title="MOLMO3 LAB", version="0.1.0", lifespan=lifespan)


class LoadModelRequest(BaseModel):
    model_id: str


class OfflineToggleRequest(BaseModel):
    offline: bool


@app.get("/api/health")
def health() -> dict[str, Any]:
    active = BACKENDS.get(_active_backend_id) if _active_backend_id else None
    return {
        "status": "ok",
        "offline_mode": model_manager.offline_mode,
        "active_backend": _active_backend_id,
        "loaded_model_id": active.loaded_model_id() if active and active.is_loaded() else None,
        "capabilities": active.capabilities().to_dict() if active else None,
    }


@app.get("/api/system")
def system_info() -> dict[str, Any]:
    return {
        "hardware": hardware_dict(),
        "offline_mode": model_manager.offline_mode,
        "active_backend": _active_backend_id,
    }


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    active = BACKENDS.get(_active_backend_id) if _active_backend_id else None
    return {
        "models": model_manager.list_statuses(),
        "loaded_model_id": active.loaded_model_id() if active and active.is_loaded() else None,
        "active_backend": _active_backend_id,
    }


@app.post("/api/models/{model_id}/provision")
def provision_model(model_id: str) -> dict[str, Any]:
    if model_id not in MODEL_CATALOG:
        raise HTTPException(status_code=404, detail=f"Unknown model_id: {model_id}")
    try:
        status = model_manager.provision(model_id)
        return {"status": "provisioned", "model": status.__dict__}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/models/{model_id}/verify")
def verify_model(model_id: str) -> dict[str, Any]:
    if model_id not in MODEL_CATALOG:
        raise HTTPException(status_code=404, detail=f"Unknown model_id: {model_id}")
    return model_manager.verify_checksums(model_id)


@app.post("/api/models/load")
def load_model(req: LoadModelRequest) -> dict[str, Any]:
    global _active_backend_id
    if req.model_id not in MODEL_CATALOG:
        raise HTTPException(status_code=404, detail=f"Unknown model_id: {req.model_id}")

    status = model_manager.get_status(req.model_id)
    if not status.downloaded:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{req.model_id}' is not downloaded yet. Provision it first.",
        )

    prof = model_manager.get_profile(req.model_id)
    backend = BACKENDS[prof.backend]
    with _infer_lock:
        for bid, b in BACKENDS.items():
            if bid != prof.backend and b.is_loaded():
                b.unload()
        info = backend.load(Path(status.local_dir), req.model_id)
        _active_backend_id = prof.backend
    return {
        "status": "loaded",
        "info": info,
        "capabilities": backend.capabilities().to_dict(),
    }


@app.post("/api/models/unload")
def unload_model() -> dict[str, str]:
    global _active_backend_id
    with _infer_lock:
        for b in BACKENDS.values():
            b.unload()
        _active_backend_id = None
    return {"status": "unloaded"}


@app.post("/api/settings/offline")
def set_offline(req: OfflineToggleRequest) -> dict[str, bool]:
    model_manager.offline_mode = req.offline
    return {"offline_mode": model_manager.offline_mode}


@app.post("/api/infer")
async def infer_image(
    prompt: str = Form(...),
    mode: str = Form("understand"),
    max_tokens: int = Form(256),
    temperature: float = Form(0.0),
    images: list[UploadFile] = File(default=[]),
) -> dict[str, Any]:
    if not _active_backend_id or not BACKENDS[_active_backend_id].is_loaded():
        raise HTTPException(status_code=400, detail="No model loaded. Load a model first.")

    backend = BACKENDS[_active_backend_id]
    with tempfile.TemporaryDirectory() as tmpdir:
        saved_paths: list[Path] = []
        for idx, up in enumerate(images):
            suffix = Path(up.filename or f"img_{idx}.png").suffix or ".png"
            dest = Path(tmpdir) / f"input_{idx}{suffix}"
            with dest.open("wb") as f:
                shutil.copyfileobj(up.file, f)
            saved_paths.append(dest)

        req = InferRequest(
            mode=mode,
            prompt=prompt,
            image_paths=saved_paths,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        with _infer_lock:
            try:
                return backend.infer(req)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/infer/video")
async def infer_video(
    prompt: str = Form(...),
    max_frames: int = Form(6),
    max_fps: float = Form(1.0),
    max_tokens: int = Form(256),
    video: UploadFile = File(...),
) -> dict[str, Any]:
    if not _active_backend_id or not BACKENDS[_active_backend_id].is_loaded():
        raise HTTPException(status_code=400, detail="No model loaded. Load a model first.")

    backend = BACKENDS[_active_backend_id]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        suffix = Path(video.filename or "clip.mp4").suffix or ".mp4"
        vid_path = tmp / f"input{suffix}"
        with vid_path.open("wb") as f:
            shutil.copyfileobj(video.file, f)

        frames = extract_video_frames(
            vid_path,
            tmp / "frames",
            max_frames=max(1, min(12, max_frames)),
            max_fps=max(0.2, min(4.0, max_fps)),
        )
        req = InferRequest(
            mode="video",
            prompt=prompt,
            video_frames=frames,
            max_tokens=max_tokens,
            temperature=0.0,
        )
        with _infer_lock:
            result = backend.infer(req)
        result["frames"] = [
            {"timestamp": ts, "index": i} for i, (ts, _) in enumerate(frames)
        ]
        return result


if FRONTEND_DIST_DIR.is_dir():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        target = FRONTEND_DIST_DIR / full_path
        if full_path and target.is_file():
            return FileResponse(target)
        return FileResponse(FRONTEND_DIST_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app:app", host=DEFAULT_HOST, port=DEFAULT_PORT, reload=False)
