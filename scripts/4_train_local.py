"""
Step 4: Local smoke-test training (10 epochs, small subset).
Goal: verify pipeline works before sending to Colab GPU.
"""
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).parent.parent
YAML = ROOT / "dataset.yaml"
RUNS = ROOT / "runs"


def train_local():
    if not YAML.exists():
        raise FileNotFoundError(f"dataset.yaml not found — run script 3 first")

    model = YOLO("yolo11n.pt")

    print("Starting local smoke-test (10 epochs, imgsz=320, batch=8)...")
    results = model.train(
        data=str(YAML),
        epochs=10,
        imgsz=320,
        batch=8,
        project=str(RUNS / "local"),
        name="smoke_test",
        patience=5,
        save=True,
        plots=True,
        verbose=True,
        workers=2,
    )

    map50 = results.results_dict.get("metrics/mAP50(B)", "N/A")
    print(f"\nSmoke-test mAP50: {map50}")
    print(f"Weights → {RUNS}/local/smoke_test/weights/best.pt")


if __name__ == "__main__":
    train_local()
