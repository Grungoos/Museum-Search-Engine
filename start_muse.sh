#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
trap 'kill 0' EXIT
(
  cd "$ROOT/backend"
  if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
  export PYTHONPATH="$PWD"
  python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
) &
(
  cd "$ROOT/frontend"
  npm run dev -- --host 127.0.0.1 --port 5173
) &
wait
