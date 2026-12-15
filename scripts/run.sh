#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

if [ ! -x ".venv/bin/python" ]; then
  echo "Environment not installed yet. Run ./scripts/install.sh first." >&2
  exit 1
fi

export MOLMO3_LAB_HOST="${MOLMO3_LAB_HOST:-127.0.0.1}"
export MOLMO3_LAB_PORT="${MOLMO3_LAB_PORT:-7860}"
URL="http://${MOLMO3_LAB_HOST}:${MOLMO3_LAB_PORT}"

echo "Starting MOLMO3 LAB on ${URL} ..."
(
  sleep 2
  if command -v open >/dev/null 2>&1; then
    open "$URL" >/dev/null 2>&1 || true
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$URL" >/dev/null 2>&1 || true
  fi
) &

exec .venv/bin/python -m uvicorn backend.app:app \
  --host "$MOLMO3_LAB_HOST" \
  --port "$MOLMO3_LAB_PORT"
