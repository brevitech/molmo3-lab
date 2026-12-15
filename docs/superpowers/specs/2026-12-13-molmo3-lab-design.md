# MOLMO3 LAB – Local Visual Intelligence: Approved Design Spec

**Project Root:** `<repo-root>` (`molmo3-lab/`)  
**Target Host & Port:** `http://127.0.0.1:7860` (localhost-only by default)  
**Model Repositories (Hugging Face `brevitech`):**
- Apple Silicon MLX track: `brevitech/molmo3-4b-mlx-4bit` (`4-bit` decoder + `BF16` vision/connector/grounding heads)
- Cross-platform GGUF track: `brevitech/molmo3-4b-gguf` (`Q4_K_M` text + `F16` mmproj + `molmo3-port.patch`)

## 1. Architecture
- **Common Platform Core (macOS, Windows, Linux):**
  - `backend/` (Python + FastAPI): hardware detection, Hugging Face provisioning + SHA-256 verification, offline enforcement, canonical grounding/mask/3D/video output parsers, SSE streaming, static frontend serving.
  - `frontend/` (React + Vite + TypeScript): compiled into `frontend/dist` and served by FastAPI on `127.0.0.1:7860` (zero Node.js runtime required for end users).
  - `backends/base.py`: `InferenceBackend` protocol decoupling UI/API from the execution engine.
- **Inference Backends:**
  1. `MLXBackend` (`mlx-vlm >= 0.8.3`) — primary backend for Apple Silicon (`arm64` macOS), built and validated first on MacBook Pro M2 Pro (16 GB RAM).
  2. `LlamaCppBackend` (`brevitech/molmo3-4b-gguf`) — cross-platform CPU/CUDA/Vulkan backend for Windows, Linux, and Intel/CPU Macs.

## 2. Capabilities (Strictly Validation-Gated)
1. **Image Understanding** (`understand`): Natural-language VQA / OCR / captioning.
2. **Object Grounding** (`point`): 2D pointing coordinates overlaid interactively on the image.
3. **Segmentation** (`segment`): Native segmentation masks rendered as toggleable PNG/alpha overlays.
4. **Spatial Intelligence** (`spatial_3d`): Depth, surface normals, camera FOV, and 3D bounding-box outputs (only enabled when parser/output format is validated on real runs).
5. **Video Intelligence** (`video`): Bounded frame extraction via `ffmpeg`, multi-frame Molmo3 prompt tags, and frame-level timeline overlays.

## 3. Privacy & Sovereignty
- All inference runs locally; images and prompts never leave the machine.
- Outbound network requests occur only when explicitly provisioning models from Hugging Face; once verified against `SHA256SUMS.txt`, Offline Mode enforces `local_files_only=True`.
- Zero external inference APIs or telemetry.
