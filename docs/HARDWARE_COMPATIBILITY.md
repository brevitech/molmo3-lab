# Hardware Compatibility Guide

## Verification Status
- **Verified End-to-End:** macOS Apple Silicon (`MacBook Pro M2 Pro, 16 GB Unified Memory`) with `MLXBackend` (`brevitech/molmo3-4b-mlx-4bit`) and `LlamaCppBackend` (`brevitech/molmo3-4b-gguf`).
- **Architecture-Ready (Pending Live Test):** Ubuntu/Linux and Windows 10/11 via `LlamaCppBackend` (`brevitech/molmo3-4b-gguf` + patched `llama-mtmd-cli`).

## Supported Configurations & System Requirements

| Platform | Hardware | Min / Rec Memory | Model Profile | Backend |
| :--- | :--- | :--- | :--- | :--- |
| **macOS Apple Silicon** *(verified)* | M1 / M2 / M3 / M4 (`arm64`) | **8 GB min** / **16 GB rec** | `mlx-4bit` (`brevitech/molmo3-4b-mlx-4bit`) | `MLXBackend` (`mlx-vlm >= 0.8.3`) |
| **macOS Apple Silicon (GGUF)** *(verified)* | M1 / M2 / M3 / M4 (`arm64`) | **8 GB min** / **16 GB rec** | `gguf-q4km` (`brevitech/molmo3-4b-gguf`) | `LlamaCppBackend` (`-ngl 99 --no-mmproj-offload`) |
| **Ubuntu / Linux CPU** *(untested)* | `x86_64` (AVX2) or `arm64` | **8 GB min** / **16 GB rec** | `gguf-q4km` (`brevitech/molmo3-4b-gguf`) | `LlamaCppBackend` (`-ngl 0 --no-mmproj-offload`) |
| **Ubuntu / Linux / Windows GPU** *(untested)* | NVIDIA CUDA or Vulkan GPU | **6 GB+ VRAM** + **8 GB RAM** | `gguf-q4km` (`brevitech/molmo3-4b-gguf`) | `LlamaCppBackend` (`-ngl 99 --no-mmproj-offload`) |
| **Windows 10/11 CPU** *(untested)* | 64-bit `x86_64` (AVX2) | **8 GB min** / **16 GB rec** | `gguf-q4km` (`brevitech/molmo3-4b-gguf`) | `LlamaCppBackend` (`-ngl 0 --no-mmproj-offload`) |

## Backend Notes & Limitations

- **Apple Silicon (`MLXBackend`):** Fastest option on M-series Macs (~`3.79 GB` resident, ~`5.33 GB` peak during single-image inference). Both the SigLIP 2 vision encoder and 4-bit Qwen3 decoder run on Metal GPU while pointing/segmentation heads remain in `BF16`. Requires a fresh KV cache per multimodal prompt.
- **Ubuntu & Windows (`LlamaCppBackend`):** Because upstream `llama.cpp` has not merged Molmo3 yet, users cannot run `LlamaCppBackend` purely from `pip`. Compile patched `llama-mtmd-cli` via `./scripts/setup_llamacpp.sh` (or `scripts\setup_llamacpp.ps1` on Windows), which builds `ggml-org/llama.cpp` at commit `4fc4ec554` with `molmo3-port.patch`, or set `MOLMO3_LLAMA_MTMD_CLI` / add `llama-mtmd-cli` to `PATH`.
- **Vision Projector Offload:** `LlamaCppBackend` always runs `--no-mmproj-offload` so the `888 MB` vision projector remains on CPU (omitting it fails to emit visual embeddings in the current patch).
- **4-bit Grounding Precision:** `Q4_K_M` GGUF shrinks total model size to `~3.66 GB` for fast VQA/captioning, though dense pointing accuracy is lower on tight coordinate ties than `BF16` MLX heads or `Q6_K`/`Q8_0` GGUF.
