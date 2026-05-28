#!/bin/bash
set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$PROJECT_DIR/venv"

echo "[1/3] Creating virtual environment..."
python3 -m venv "$VENV_DIR"

echo "[2/3] Activating and upgrading pip..."
source "$VENV_DIR/bin/activate"
pip install --upgrade pip --quiet

echo "[3/3] Installing dependencies..."
pip install -r "$PROJECT_DIR/requirements.txt" --quiet

echo ""
echo "Done. Activate with:"
echo "  source $VENV_DIR/bin/activate"
