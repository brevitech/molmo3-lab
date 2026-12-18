"""Unit and integration tests for DepthEngine metric depth and 3D ruler."""

import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app import app
from backend.core.depth_engine import measure_3d_distance

DEPTH_ONNX = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "depth-anything-v2-metric-indoor-small-onnx"
    / "model.onnx"
)
MLX_DIR = Path(__file__).resolve().parent.parent / "models" / "molmo3-4b-mlx-4bit"


def test_measure_3d_distance_geometry():
    # Uniform depth plane at 2.0m, 90 deg horizontal FOV -> fx = W/2
    depth_hw = np.full((200, 400), 2.0, dtype=np.float32)
    # x=0.25 -> u=100 (cx=200 => dx=-0.5*2/200? wait: (100-200)*2/200 = -1.0m)
    # x=0.75 -> u=300 => +1.0m -> total lateral span = 2.0m
    res = measure_3d_distance(depth_hw, 0.25, 0.5, 0.75, 0.5, hfov_deg=90.0)
    assert abs(res["distance_m"] - 2.0) < 1e-2
    assert abs(res["dz_m"]) < 1e-3
    assert abs(res["dx_m"] - 2.0) < 1e-2


@pytest.mark.skipif(not DEPTH_ONNX.is_file(), reason="Depth Anything ONNX model not provisioned")
def test_depth_map_and_point_measure_api(monkeypatch):
    monkeypatch.setenv("MOLMO3_LAB_AUTOLOAD", "0")
    with TestClient(app) as client:
        r_ver = client.post("/api/models/depth-indoor-small/verify")
        assert r_ver.status_code == 200
        assert r_ver.json()["verified"] is True

        im = Image.new("RGB", (384, 384), "white")
        draw = ImageDraw.Draw(im)
        draw.ellipse([60, 120, 160, 220], fill=(220, 30, 30))
        draw.rectangle([230, 120, 330, 220], fill=(30, 80, 220))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        buf.seek(0)

        r_map = client.post("/api/depth/map", files={"image": ("scene.png", buf, "image/png")})
        assert r_map.status_code == 200
        d = r_map.json()
        assert d["heatmap_data_url"].startswith("data:image/png;base64,")
        assert len(d["grid_m"]) == d["grid_w"] * d["grid_h"]
        assert d["min_m"] <= d["max_m"]

        buf.seek(0)
        r_meas = client.post(
            "/api/depth/measure",
            data={"x1": "0.28", "y1": "0.44", "x2": "0.73", "y2": "0.44", "hfov_deg": "60"},
            files={"image": ("scene.png", buf, "image/png")},
        )
        assert r_meas.status_code == 200
        m = r_meas.json()["measurement"]
        assert m["distance_m"] > 0
        assert m["hfov_deg"] == 60.0


@pytest.mark.skipif(
    not (DEPTH_ONNX.is_file() and (MLX_DIR / "model.safetensors").is_file()),
    reason="Both MLX and Depth ONNX models required",
)
def test_molmo3_plus_depth_semantic_measure(monkeypatch):
    monkeypatch.delenv("MOLMO3_LAB_AUTOLOAD", raising=False)
    with TestClient(app) as client:
        im = Image.new("RGB", (384, 384), "white")
        draw = ImageDraw.Draw(im)
        draw.ellipse([60, 120, 160, 220], fill=(220, 30, 30))
        draw.rectangle([230, 120, 330, 220], fill=(30, 80, 220))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        buf.seek(0)

        r = client.post(
            "/api/depth/measure",
            data={"label_a": "red circle", "label_b": "blue square", "auto_fov": "false"},
            files={"image": ("scene.png", buf, "image/png")},
        )
        assert r.status_code == 200
        m = r.json()["measurement"]
        assert m["label_a"] == "red circle"
        assert m["label_b"] == "blue square"
        assert m["distance_m"] > 0
        assert m["x1_norm"] < m["x2_norm"]
