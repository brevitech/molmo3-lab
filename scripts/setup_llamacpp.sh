#!/usr/bin/env bash
set -euo pipefail

# Build patched llama-mtmd-cli (ggml-org/llama.cpp @ 4fc4ec554 + patches/molmo3-port.patch)
# Required for Ubuntu / Linux / Intel Mac / GGUF backend until Molmo3 merges upstream.
# Usage:
#   ./scripts/setup_llamacpp.sh
#   CMAKE_ARGS="-DGGML_CUDA=ON" ./scripts/setup_llamacpp.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
TARGET_DIR="$ROOT_DIR/llama.cpp-molmo3"
PATCH_URL="https://huggingface.co/brevitech/molmo3-4b-gguf/resolve/main/patches/molmo3-port.patch"
PATCH_FILE="$ROOT_DIR/models/molmo3-port.patch"
CMAKE_ARGS="${CMAKE_ARGS:--DGGML_NATIVE=ON}"

mkdir -p "$ROOT_DIR/models"
if [ ! -f "$PATCH_FILE" ]; then
  echo "==> Downloading molmo3-port.patch from brevitech/molmo3-4b-gguf..."
  curl -fL "$PATCH_URL" -o "$PATCH_FILE"
fi

if [ ! -d "$TARGET_DIR" ]; then
  echo "==> Cloning ggml-org/llama.cpp..."
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "$TARGET_DIR"
fi

cd "$TARGET_DIR"
git checkout 4fc4ec554
git -c user.name="molmo3-lab" -c user.email="builder@localhost" am "$PATCH_FILE"

echo "==> Building llama-mtmd-cli ($CMAKE_ARGS)..."
cmake -B build $CMAKE_ARGS
cmake --build build -j --target llama-mtmd-cli

echo ""
echo "Done! Built binary at: $TARGET_DIR/build/bin/llama-mtmd-cli"
echo "MOLMO3 LAB detects it automatically, or set:"
echo "  export MOLMO3_LLAMA_MTMD_CLI=\"$TARGET_DIR/build/bin/llama-mtmd-cli\""
