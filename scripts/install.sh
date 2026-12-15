#!/usr/bin/env bash
set -euo pipefail

# Cross-platform installer for macOS & Linux
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found. Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "==> Creating Python 3.12 virtual environment..."
uv venv .venv --python 3.12

echo "==> Installing Python dependencies..."
uv pip install --python .venv/bin/python -r requirements.txt

if command -v npm >/dev/null 2>&1 && [ -f "$ROOT_DIR/frontend/package.json" ]; then
  echo "==> Building frontend static assets..."
  cd "$ROOT_DIR/frontend"
  npm install
  npm run build
  cd "$ROOT_DIR"
elif [ ! -d "$ROOT_DIR/frontend/dist" ]; then
  echo "Warning: npm not found and prebuilt frontend/dist is missing." >&2
else
  echo "==> Using prebuilt frontend/dist assets (npm not required)."
fi

echo ""
echo "Installation complete! Launch MOLMO3 LAB with:"
echo "  ./scripts/run.sh"
echo ""
echo "Note for Ubuntu / Linux / Intel Mac (GGUF backend):"
echo "  Run ./scripts/setup_llamacpp.sh to compile patched llama-mtmd-cli (commit 4fc4ec554 + molmo3-port.patch)."
