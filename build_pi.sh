#!/usr/bin/env bash
# Build the Raspberry Pi program:  dist/DisplayTester/DisplayTester
# Run ON the Raspberry Pi (64-bit Raspberry Pi OS, Bookworm or newer):
#     chmod +x build_pi.sh && ./build_pi.sh
# PyInstaller cannot build a Pi program on Windows; this script does everything on the Pi.
set -e
cd "$(dirname "$0")"

if [ "$(uname -m)" != "aarch64" ]; then
    echo "Warning: this is $(uname -m), not 64-bit ARM. Use the 64-bit Raspberry Pi OS:"
    echo "OpenCV is not published for 32-bit Pi OS, so the install below may fail."
fi

echo "== system packages (needs sudo once) =="
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev libgl1 libglib2.0-0 v4l-utils

echo "== Python environment (.venv) =="
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt pyinstaller

echo "== quick self-test =="
.venv/bin/python tests/test_dataset.py

echo "== build =="
.venv/bin/python -m PyInstaller --noconfirm --clean DisplayTester.spec

echo
echo "Done:  dist/DisplayTester/DisplayTester"
echo "Run:   ./dist/DisplayTester/DisplayTester              (opens the browser)"
echo "       ./dist/DisplayTester/DisplayTester --no-browser (headless: open http://<pi-ip>:5000 elsewhere)"
