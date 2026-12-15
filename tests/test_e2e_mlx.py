"""End-to-end API + MLXBackend integration tests (runs when local MLX weights exist)."""

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app import app

MLX_DIR = Path(__file__).resolve().parent.parent / "models" / "molmo3-4b-mlx-4bit"


@pytest.mark.skipif(not (MLX_DIR / "model.safetensors").is_file(), reason="Local MLX weights not provisioned")
def test_e2e_mlx_api_flow(monkeypatch):
    monkeypatch.delenv("MOLMO3_LAB_AUTOLOAD", raising=False)
    with TestClient(app) as client:
        # Verify startup auto-loaded mlx-4bit
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["loaded_model_id"] == "mlx-4bit"

        # Serve compiled SPA root
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "MOLMO3 LAB" in r_root.text

        # Verify SHA256SUMS.txt
        r_ver = client.post("/api/models/mlx-4bit/verify")
        assert r_ver.status_code == 200
        assert r_ver.json()["verified"] is True

        # Build in-memory test PNG
        im = Image.new("RGB", (384, 384), "white")
        draw = ImageDraw.Draw(im)
        draw.ellipse([70, 70, 170, 170], fill=(220, 30, 30))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        buf.seek(0)

        # Pointing request via FastAPI /api/infer
        r_inf = client.post(
            "/api/infer",
            data={"prompt": "Point to the red circle.", "mode": "point", "max_tokens": "64"},
            files={"images": ("test.png", buf, "image/png")},
        )
        assert r_inf.status_code == 200
        body = r_inf.json()
        assert len(body["points"]) >= 1
        assert body["metrics"]["backend"] == "mlx"

        # Unload cleanly
        r_un = client.post("/api/models/unload")
        assert r_un.status_code == 200
