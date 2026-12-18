<div align="center">
  <a href="https://github.com/allenai/molmo3">
    <img src="https://raw.githubusercontent.com/allenai/molmo3/main/assets/molmo-3-lockup-pink.png" alt="Molmo 3 Logo (Allen Institute for AI)" width="560" />
  </a>
  <h1>MOLMO3 LAB</h1>
  <p><em>Molmo 3 logo and base model by <a href="https://allenai.org/">Allen Institute for AI (Ai2)</a></em></p>
</div>

<p align="center">
  <a href="LICENSE">
    <img alt="License Apache-2.0" src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" />
  </a>
  <a href="https://allenai.org/blog/molmo3">
    <img alt="Ai2 Molmo3 Blog" src="https://img.shields.io/badge/Molmo3-blog-F0529C" />
  </a>
  <a href="https://allenai.org/papers/molmo3">
    <img alt="Ai2 Technical Report" src="https://img.shields.io/badge/paper-technical%20report-blue" />
  </a>
  <a href="https://huggingface.co/allenai/Molmo3-4B">
    <img alt="Ai2 HF Model" src="https://img.shields.io/badge/%F0%9F%A4%97%20allenai-Molmo3--4B-yellow" />
  </a>
  <a href="https://huggingface.co/brevitech/molmo3-4b-mlx-4bit">
    <img alt="Brevitech MLX 4-bit" src="https://img.shields.io/badge/%F0%9F%A4%97%20brevitech-MLX--4bit-brightgreen" />
  </a>
  <a href="https://huggingface.co/brevitech/molmo3-4b-gguf">
    <img alt="Brevitech GGUF Q4_K_M" src="https://img.shields.io/badge/%F0%9F%A4%97%20brevitech-GGUF--Q4__K__M-informational" />
  </a>
</p>

Built over [`allenai/Molmo3-4B`](https://huggingface.co/allenai/Molmo3-4B) by Allen Institute for AI (Ai2) under Apache-2.0 weights — a lightweight, localhost-only GUI workbench (`http://127.0.0.1:7860`) for running Molmo3-4B interactively on consumer hardware.

- **100% Local & Private:** Runs on `127.0.0.1:7860`. Images, videos, and prompts never leave your machine.
- **Visual Modes:** Understand (VQA/OCR), 2D Pointing, Image Segmentation, Spatial 3D (with **Depth Anything V2 Metric ONNX** heatmap + 3D object-to-object ruler), and Video Frame Tracking.
- **Auto-Ready:** Downloads & verifies weights from `brevitech` Hugging Face repos, then auto-loads on future launches.

---

## Setup (3 Steps)

### Mac (Apple Silicon M1/M2/M3/M4 — Verified)

```bash
git clone https://github.com/brevitech/molmo3-lab.git
cd molmo3-lab
./scripts/install.sh
./scripts/run.sh
```

1. Open **`http://127.0.0.1:7860`** (opens automatically).
2. Click **Models & Checksums** → **Download from HF** (`Molmo3-4B MLX 4-bit`) → **Load Model**.
3. Next time you run `./scripts/run.sh`, it loads automatically. Toggle **Offline Lock: ON** for air-gapped use.

### Ubuntu / Linux

```bash
sudo apt update && sudo apt install -y git cmake build-essential curl
git clone https://github.com/brevitech/molmo3-lab.git
cd molmo3-lab
./scripts/install.sh
./scripts/setup_llamacpp.sh   # or: CMAKE_ARGS="-DGGML_CUDA=ON" ./scripts/setup_llamacpp.sh
./scripts/run.sh
```

### Windows 10 / 11

```powershell
git clone https://github.com/brevitech/molmo3-lab.git
cd molmo3-lab
powershell -ExecutionPolicy Bypass -File scripts\install.ps1
powershell -ExecutionPolicy Bypass -File scripts\setup_llamacpp.ps1
.\scripts\run.bat
```

> **Ubuntu & Windows Note:** Upstream `llama.cpp` does not include Molmo3 yet, so `LlamaCppBackend` cannot run from `pip` alone. Run `setup_llamacpp` above (builds `llama-mtmd-cli` at commit `4fc4ec554` with `molmo3-port.patch` from `brevitech/molmo3-4b-gguf`) or set `MOLMO3_LLAMA_MTMD_CLI` / add it to `PATH`. Then download `Molmo3-4B Q4_K_M GGUF` in **Models & Checksums**.

---

## Minimum System Requirements

| OS | Minimum | Recommended | Disk Free |
| :--- | :--- | :--- | :--- |
| **macOS (Apple Silicon)** | M1+, **8 GB RAM**, macOS 13.5+ | **16 GB RAM** | **~6 GB** |
| **Ubuntu / Linux** *(untested)* | 64-bit CPU (AVX2), **8 GB RAM** | **16 GB RAM** or **6 GB+ VRAM** GPU | **~7 GB** |
| **Windows 10 / 11** *(untested)* | 64-bit CPU (AVX2), **8 GB RAM** | **16 GB RAM** or **6 GB+ VRAM** GPU | **~7 GB** |

---

## Updating Later

Keep your downloaded models intact and pull new app features anytime:

```bash
git pull
./scripts/install.sh   # or install.ps1 on Windows
./scripts/run.sh       # or run.bat on Windows
```

---

## Docs, Credits & License

- **Docs:** [`docs/HARDWARE_COMPATIBILITY.md`](docs/HARDWARE_COMPATIBILITY.md) · [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)
- **Credits:**
  - [**Allen Institute for AI (Ai2)**](https://allenai.org/) for [`allenai/Molmo3-4B`](https://huggingface.co/allenai/Molmo3-4B) (`Apache-2.0`; see Ai2's [Model Card](https://huggingface.co/allenai/Molmo3-4B) and [Responsible Use Guidelines](https://allenai.org/responsible-use))
  - [`mlx-vlm`](https://github.com/Blaizzy/mlx-vlm) & [`VisualInference/Molmo3-4B-MLX-4bit`](https://huggingface.co/VisualInference/Molmo3-4B-MLX-4bit) (`brevitech/molmo3-4b-mlx-4bit`)
  - [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) & [`mu2solutions/Molmo3-4B-GGUF`](https://huggingface.co/mu2solutions/Molmo3-4B-GGUF) (`brevitech/molmo3-4b-gguf`)
  - [Depth Anything V2](https://github.com/DepthAnything/DepthAnything-V2) & [`77ukhtar/depth-anything-v2-metric-onnx`](https://huggingface.co/77ukhtar/depth-anything-v2-metric-onnx) (`Apache-2.0`, indoor metric depth sidecar)
- **License:** [**Apache 2.0**](LICENSE) — Copyright 2026 Brevitech (independent project, not affiliated with Ai2).
