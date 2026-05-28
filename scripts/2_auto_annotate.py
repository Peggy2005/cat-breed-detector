"""
Step 2: Auto-annotate with YOLO11n pretrained on COCO.
- Detects cat bounding boxes (COCO class 15)
- Assigns breed class from folder name
- Falls back to full-image bbox if no cat detected (conf < threshold)
Output: data/labeled/{breed}/images/ and data/labeled/{breed}/labels/
"""
import shutil
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).parent.parent
RAW_DIR = ROOT / "data" / "raw"
LABELED_DIR = ROOT / "data" / "labeled"

BREEDS = ["abyssinian", "tabby", "calico", "black_cat", "maine_coon"]
CLASS_MAP = {b: i for i, b in enumerate(BREEDS)}

COCO_CAT_CLASS = 15
CONF_THRESHOLD = 0.25
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def annotate_breed(breed: str, model: YOLO) -> dict:
    class_id = CLASS_MAP[breed]
    raw_dir = RAW_DIR / breed
    img_out = LABELED_DIR / breed / "images"
    lbl_out = LABELED_DIR / breed / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    stats = {"detected": 0, "fallback": 0, "skipped": 0, "total": 0}

    images = [p for p in raw_dir.iterdir() if p.suffix.lower() in IMG_EXTS]

    for img_path in images:
        try:
            results = model(str(img_path), verbose=False, imgsz=640)
        except Exception:
            stats["skipped"] += 1
            continue

        best_box = None
        best_conf = 0.0

        for r in results:
            for box in r.boxes:
                if int(box.cls[0]) == COCO_CAT_CLASS:
                    conf = float(box.conf[0])
                    if conf > best_conf:
                        best_conf = conf
                        xywhn = box.xywhn[0].tolist()
                        best_box = xywhn

        if best_box is not None and best_conf >= CONF_THRESHOLD:
            stats["detected"] += 1
        else:
            # Full image fallback — still useful for classification-style detection
            best_box = [0.5, 0.5, 1.0, 1.0]
            stats["fallback"] += 1

        # Determine output suffix (convert webp → jpg)
        suffix = img_path.suffix.lower()
        if suffix == ".webp":
            suffix = ".jpg"
        dest_img = img_out / (img_path.stem + suffix)

        if suffix != img_path.suffix.lower():
            from PIL import Image
            Image.open(img_path).convert("RGB").save(dest_img)
        else:
            shutil.copy2(img_path, dest_img)

        x, y, w, h = best_box
        lbl_path = lbl_out / (img_path.stem + ".txt")
        with open(lbl_path, "w") as f:
            f.write(f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

        stats["total"] += 1

    return stats


def main():
    print("Loading YOLO11n (pretrained COCO)...")
    model = YOLO("yolo11n.pt")

    for breed in BREEDS:
        print(f"\n[{breed}] (class {CLASS_MAP[breed]})")
        stats = annotate_breed(breed, model)
        print(f"  detected={stats['detected']} fallback={stats['fallback']} "
              f"skipped={stats['skipped']} total={stats['total']}")

    print("\nAnnotation complete.")


if __name__ == "__main__":
    main()
