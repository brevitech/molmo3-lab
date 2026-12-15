"""Unit tests for ModelManager checksums, offline mode, llama.cpp discovery, and FastAPI routes."""

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import app
from backend.backends.llamacpp_backend import find_llama_mtmd_cli
from backend.core.model_manager import ModelManager, write_checksums


def test_checksum_verification_and_offline_guard(tmp_path: Path):
    mm = ModelManager(models_dir=tmp_path)
    model_dir = mm.model_path("mlx-4bit")
    model_dir.mkdir(parents=True)
    for fname in ("config.json", "model.safetensors", "tokenizer.json"):
        (model_dir / fname).write_text(f"dummy:{fname}", encoding="utf-8")

    write_checksums(model_dir)
    status = mm.get_status("mlx-4bit")
    assert status.downloaded is True
    assert status.checksums_present is True

    res = mm.verify_checksums("mlx-4bit")
    assert res["verified"] is True

    # Corrupt one file and ensure mismatch is caught
    (model_dir / "config.json").write_text("tampered", encoding="utf-8")
    res_bad = mm.verify_checksums("mlx-4bit")
    assert res_bad["verified"] is False
    assert res_bad["status"] == "mismatch"

    # Offline mode must refuse downloading a missing model
    mm.offline_mode = True
    try:
        mm.provision("gguf-q4km")
        raise AssertionError("Expected offline error")
    except RuntimeError as exc:
        assert "Offline mode" in str(exc)


def test_find_llama_mtmd_cli_env_override(tmp_path: Path, monkeypatch):
    fake_bin = tmp_path / "llama-mtmd-cli"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("MOLMO3_LLAMA_MTMD_CLI", str(fake_bin))
    assert find_llama_mtmd_cli() == fake_bin


def test_api_health_and_system_endpoints(monkeypatch):
    monkeypatch.setenv("MOLMO3_LAB_AUTOLOAD", "0")
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_sys = client.get("/api/system")
        assert r_sys.status_code == 200
        assert "hardware" in r_sys.json()

        r_models = client.get("/api/models")
        assert r_models.status_code == 200
        ids = [m["id"] for m in r_models.json()["models"]]
        assert "mlx-4bit" in ids
        assert "gguf-q4km" in ids
