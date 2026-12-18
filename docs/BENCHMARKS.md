# Validation & Benchmark Report

All measurements below were recorded directly on **Apple MacBook Pro (M2 Pro, `arm64`, 16 GB Unified Memory)** without mocked backends.

## 1. `MLXBackend` (`brevitech/molmo3-4b-mlx-4bit`, `mlx-vlm==0.8.4`, `mlx==0.32.5`)

- **Model footprint on disk:** `3.98 GB` (`3.7 GiB` `model.safetensors` + tokenizer/config/modeling)
- **Model load time:** `1.96 s` (`3,787.2 MB` unified memory)
- **Test inputs:** `384×384` synthetic multi-shape PNG (`shapes.png`) and 4-frame `384×384` synthetic MP4 (`clip.mp4`)

| Mode | Total Latency | Decode Speed | Peak Memory (Metal / RSS) | Verified Output |
| :--- | :--- | :--- | :--- | :--- |
| **Understand (VQA)** | `5,594.0 ms` | `38.42 tok/s` | `5,289.2 MB` | Natural-language scene description (`85` gen tokens) |
| **Point (Grounding)** | `3,373.2 ms` | `35.73 tok/s` | `5,325.7 MB` | Pointed to red circle at `(109.6, 122.1)` px (`conf=0.9997`) |
| **Segment (Mask)** | `3,353.9 ms` | `33.87 tok/s` | `5,325.0 MB` | Decoded COCO RLE mask (`8,005 px` on `384×384` canvas) |
| **Spatial 3D** | `3,641.5 ms` | `35.51 tok/s` | `5,329.6 MB` | Parsed `points_3d` (`depth_m=-1.0` on flat 2D synthetic drawing) |
| **Video (4 frames)** | `2,517.6 ms` | `37.53 tok/s` | `4,967.9 MB` | Produced `4` frame-level `video_tracks` (`361` prompt tokens) |

## 2. `LlamaCppBackend` (`brevitech/molmo3-4b-gguf`, `llama.cpp` `4fc4ec554` + `molmo3-port.patch`)

- **Model footprint on disk:** `3.66 GB` (`2.77 GB` `Q4_K_M` + `888 MB` `mmproj-f16`)
- **Test input:** `384×384` multi-shape PNG (`-c 4096 -t 6 --temp 0 --no-mmproj-offload`)

| Mode | Flags | Vision Encode (`384×384`) | Decode Speed | Verified Output |
| :--- | :--- | :--- | :--- | :--- |
| **CPU-only** | `-ngl 0 --no-mmproj-offload` | `10,273 ms` | `~32 tok/s` | Accurate VQA + `GROUNDING picks: (363,1,2)` |
| **Metal GPU** | `-ngl 99 --no-mmproj-offload` | `9,993 ms` | `~51 tok/s` | Accurate VQA + `GROUNDING picks: (363,1,2)` |

## 3. `DepthEngine` Sidecar (`77ukhtar/depth-anything-v2-metric-onnx`, `onnxruntime==1.32.0`)

- **Model footprint on disk:** `98.9 MB` (`Depth-Anything-V2-Metric-Hypersim-Small`, `518×518` static ONNX, `max_depth=20 m`)
- **Measured on Apple M2 Pro (`CPUExecutionProvider`):**
  - Load time: `102.4 ms`
  - Single-image inference (`518×518`): `332.8 ms` (`CoreMLExecutionProvider` was bypassed after measuring `21,196.5 ms` compile / `631.7 ms` inference across 80 graph partitions)

## 4. Documented Limitations

1. **`llama.cpp` vision projector CPU constraint:** `--no-mmproj-offload` is required in the current `molmo3-port.patch` build even when `-ngl 99` is passed for GPU text offloading.
2. **`Q4_K_M` dense pointing variance:** `Q4_K_M` GGUF keeps grounding tensors in `F16` and passes simple pointing checks, but upstream `molmo3-port.patch` benchmarks note `4/10` picks on tight coordinate ties vs `8/10` on `Q6_K`/`Q8_0`. For Apple Silicon, `MLXBackend` preserves grounding and vision heads in `BF16`.
3. **2D synthetic inputs vs metric 3D depth:** Flat synthetic drawings return `depth_m=-1.0` (unattainable/non-metric) on `points_3d`; real-world camera scenes are required for positive metric depth estimates and 3D bounding boxes.
4. **MLX cache constraints:** `mlx-vlm`'s Molmo3 port requires a fresh KV cache per multimodal prompt and does not support KV-cache quantization or prefix-cache reuse.
