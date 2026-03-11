#!/usr/bin/env bash
# Run the Kriging Streamlit app using the project venv.
# Usage: from Kriging/ run ./run_app.sh

set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
VENV="$ROOT/.venv"
APP="$ROOT/streamlit/app.py"

if [[ ! -d "$VENV" ]]; then
  echo "Creating venv at $VENV with Python 3.12..."
  python3.12 -m venv "$VENV" || {
    echo "If venv creation failed, on Debian/Ubuntu run: sudo apt install python3.12-venv"
    exit 1
  }
fi
if [[ ! -x "$VENV/bin/pip" ]]; then
  echo "Venv has no pip. On Debian/Ubuntu run: sudo apt install python3.12-venv"
  echo "Then: rm -rf $VENV && python3.12 -m venv $VENV"
  exit 1
fi
if ! "$VENV/bin/python" -c "import streamlit" 2>/dev/null; then
  echo "Installing dependencies..."
  "$VENV/bin/pip" install -r "$ROOT/streamlit/requirements.txt"
fi

"$VENV/bin/streamlit" run "$APP" --server.headless true
