#!/bin/bash
set -e
cd "$(dirname "$0")/.."

VENV="./venv/bin/python"
if [ ! -f "$VENV" ]; then
    echo "venv not found — run setup.sh first"
    exit 1
fi

echo "========================================="
echo " Cat Breed Detector — Full Pipeline"
echo "========================================="

echo ""
echo "[Step 1] Scraping images..."
$VENV scripts/1_scrape_images.py

echo ""
echo "[Step 2] Auto-annotating with YOLO11n..."
$VENV scripts/2_auto_annotate.py

echo ""
echo "[Step 3] Preparing dataset splits..."
$VENV scripts/3_prepare_dataset.py

echo ""
echo "[Step 4] Local smoke-test training..."
$VENV scripts/4_train_local.py

echo ""
echo "Pipeline complete."
echo "Next: upload data/dataset/ to Google Drive, run notebooks/colab_train.ipynb"
