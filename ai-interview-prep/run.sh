#!/usr/bin/env bash
# Start AI Interview Prep on http://127.0.0.1:8000 (override with PORT=8001 ./run.sh)
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  echo "Creating virtual environment…"
  python3 -m venv .venv
fi

source .venv/bin/activate
pip install -q -r requirements.txt

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env — add an API key there for live AI feedback (demo mode works without one)."
fi

PORT="${PORT:-8000}"
if python3 - "$PORT" <<'PY'
import socket
import sys

port = int(sys.argv[1])
sock = socket.socket()
sock.settimeout(0.5)
try:
    in_use = sock.connect_ex(("127.0.0.1", port)) == 0
finally:
    sock.close()
sys.exit(0 if in_use else 1)
PY
then
  echo "Port $PORT is already in use."
  echo "Stop the other server, or start on a different port: PORT=8001 ./run.sh"
  exit 1
fi

exec uvicorn app.main:app --reload --port "$PORT"
