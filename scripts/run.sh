#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

#use local project virtualenv if present
if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
else
  PY="python3"
fi

CMD="${1:-all}"
shift || true

export PYTHONPATH="$ROOT_DIR/src"
exec "$PY" -m grid_lakehouse "$CMD" "$@"
