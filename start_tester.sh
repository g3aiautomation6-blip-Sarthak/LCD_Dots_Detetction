#!/usr/bin/env bash
# Start the display board tester from source on Linux / Raspberry Pi (it opens the browser by itself).
#   ./start_tester.sh               normal start
#   ./start_tester.sh --no-browser  headless Pi: open http://<pi-ip>:5000 from another computer
cd "$(dirname "$0")"
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
exec "$PY" webapp/app.py "$@"
