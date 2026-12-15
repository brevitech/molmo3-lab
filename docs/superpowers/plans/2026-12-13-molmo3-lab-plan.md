# MOLMO3 LAB Implementation Plan

> **For agentic workers:** Build and verify step-by-step. Never claim a capability or benchmark without running it locally.

**Goal:** Deliver a portable, offline-capable local visual intelligence workbench (`MOLMO3 LAB`) at `http://127.0.0.1:7860`, starting with `MLXBackend` on Apple Silicon M2 Pro and backed by `brevitech/molmo3-4b-mlx-4bit` + `brevitech/molmo3-4b-gguf`.

## Tasks
1. **Provision & Validate `mlx-vlm` on M2 Pro:** Create `.venv` (Python 3.12), test `Molmo3-4B-MLX-4bit` across VQA, Pointing, Segmentation, Spatial 3D, and multi-frame Video to inspect exact outputs and timings.
2. **Publish `brevitech/molmo3-4b-mlx-4bit`:** Package `LICENSE`, `SHA256SUMS.txt`, and `README.md` with real M2 Pro benchmarks, then upload to `brevitech/molmo3-4b-mlx-4bit`.
3. **Backend Core & Tests (`backend/`):** Implement `config.py`, `core/hardware.py`, `core/model_manager.py`, `core/parsers.py`, `backends/base.py`, `backends/mlx_backend.py`, and `app.py` with `pytest` unit + integration tests.
4. **Cross-Platform Adapter (`backends/llamacpp_backend.py`):** Implement `LlamaCppBackend` targeting `brevitech/molmo3-4b-gguf` (`llama-mtmd-cli`), keeping the exact same `InferenceBackend` interface and capability flags.
5. **Frontend Workbench (`frontend/`):** Build React + Vite + TypeScript UI (`MOLMO3 LAB – Explore Visual Intelligence`) with image/video upload, capability tabs, SVG/Canvas point/mask/3D overlays, model provisioning/SHA-256 drawer, offline indicator, and telemetry bar. Compile `frontend/dist` for single-port FastAPI serving.
6. **Installers & Documentation (`scripts/`, `docs/`):** Create `install.sh`, `run.sh`, `install.ps1`, `run.bat`, `README.md`, `docs/HARDWARE_COMPATIBILITY.md`, and `docs/BENCHMARKS.md` using verified end-to-end metrics.
