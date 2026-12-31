#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python="$root/.venv/bin/python"
if [ ! -x "$python" ]; then
    python="python3"
fi
cd "$root"
exec "$python" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
