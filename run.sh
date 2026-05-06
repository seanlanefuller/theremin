#!/usr/bin/env bash

clear

set -e

VENV_DIR="venv"
PYTHON_BIN="python3"
SCRIPT="theremin.py"

# ------------------------------------------------------------
# 1. Create venv if it doesn't exist
# ------------------------------------------------------------
if [ ! -d "$VENV_DIR" ]; then
    echo "[+] Creating virtual environment..."
    $PYTHON_BIN -m venv $VENV_DIR
fi

# ------------------------------------------------------------
# 2. Activate venv
# ------------------------------------------------------------
echo "[+] Activating virtual environment..."
source "$VENV_DIR/bin/activate"

pip install --upgrade mediapipe

# ------------------------------------------------------------
# 6. Run 
# ------------------------------------------------------------
echo "[+] Running $SCRIPT..."
python "$SCRIPT"

# ------------------------------------------------------------
# 7. Deactivate venv
# ------------------------------------------------------------
echo "[+] Deactivating virtual environment..."
deactivate
