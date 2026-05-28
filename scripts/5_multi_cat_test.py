"""
Step 5: Scrape 20 multi-cat photos and run breed detection inference.
Output: data/multi_cat_test/results/  (annotated images)
"""
import shutil
from pathlib import Path
from icrawler.builtin import BingImageCrawler
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).parent.parent
TEST_DIR = ROOT / "data" / "multi_cat_test"
RAW_DIR = TEST_DIR / "raw"
RESULTS_DIR = TEST_DIR / "results"
MODEL_PATH = ROOT / "models" / "best_colab.pt"

QUERIES = [
    "multiple cats together photo",
    "two cats different breeds sitting",
    "group of cats various breeds",
    "three cats indoor photo",
    "cats playing together portrait",
]

TARGET = 20
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def scrape_multi_cat_images():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    collected = 0

    for i, query in enumerate(QUERIES):
        if collected >= TARGET:
            break
        need = TARGET - collected + 5
        tmp = RAW_DIR / f"_tmp_{i}"
        tmp.mkdir(exist_ok=True)

        print(f"  Query: {query}")
        try:
            crawler = BingImageCrawler(
                storage={"root_dir": str(tmp)},
                feeder_threads=1, parser_threads=2, downloader_threads=4,
                log_level=40,
            )
            crawler.crawl(keyword=query, max_num=need, min_size=(300, 300),
                          filters={"type": "photo"})
        except Exception as e:
            print(f"  Warning: {e}")

        for f in tmp.iterdir():
            if collected >= TARGET:
                break
            if f.suffix.lower() in IMG_EXTS:
                try:
                    img = Image.open(f)
                    img.verify()
                    suffix = ".jpg" if f.suffix.lower() == ".webp" else f.suffix.lower()
                    dest = RAW_DIR / f"multi_{collected:03d}{suffix}"
                    if f.suffix.lower() == ".webp":
                        Image.open(f).convert("RGB").save(dest)
                    else:
                        shutil.copy2(f, dest)
                    collected += 1
                except Exception:
                    pass
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"  Collected {collected} images")
    return collected


def run_inference():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nLoading model: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))

    images = sorted([p for p in RAW_DIR.iterdir()
                     if p.suffix.lower() in IMG_EXTS and not p.name.startswith("_")])
    print(f"Running inference on {len(images)} images...\n")

    summary = []

    for img_path in images:
        results = model(str(img_path), conf=0.3, verbose=False)
        r = results[0]

        detections = []
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            name = model.names[cls_id]
            detections.append(f"{name}({conf:.2f})")

        # Save annotated image
        annotated = r.plot()
        out_path = RESULTS_DIR / img_path.name
        Image.fromarray(annotated[..., ::-1]).save(out_path)

        det_str = ", ".join(detections) if detections else "no cat detected"
        print(f"  {img_path.name}: {det_str}")
        summary.append({"file": img_path.name, "detections": detections})

    return summary


def main():
    print("=== Multi-Cat Detection Test ===\n")
    print("[1] Scraping multi-cat images...")
    n = scrape_multi_cat_images()

    if n == 0:
        print("No images scraped, exiting.")
        return

    print("\n[2] Running breed detection...")
    summary = run_inference()

    detected = sum(1 for s in summary if s["detections"])
    total_boxes = sum(len(s["detections"]) for s in summary)

    print(f"\n=== Summary ===")
    print(f"Images processed : {len(summary)}")
    print(f"Images with cats : {detected}")
    print(f"Total detections : {total_boxes}")
    print(f"Avg per image    : {total_boxes/len(summary):.1f}")
    print(f"Results saved to : {RESULTS_DIR}")


if __name__ == "__main__":
    main()
