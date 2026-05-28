"""
Step 1: Scrape cat breed images using BingImageCrawler.
Output: data/raw/{breed}/  (200 validated images per breed)
"""
import os
import sys
import shutil
from pathlib import Path
from PIL import Image
from icrawler.builtin import BingImageCrawler

ROOT = Path(__file__).parent.parent
RAW_DIR = ROOT / "data" / "raw"

BREED_QUERIES = {
    "abyssinian": [
        "Abyssinian cat breed photo",
        "Abyssinian cat close up face",
        "Abyssinian kitten",
    ],
    "tabby": [
        "tabby cat striped domestic photo",
        "mackerel tabby cat face",
        "grey tabby cat portrait",
    ],
    "calico": [
        "calico cat three color white orange black",
        "calico domestic cat photo",
        "tortoiseshell calico cat",
    ],
    "black_cat": [
        "pure black domestic cat photo",
        "solid black cat portrait",
        "all black shorthair cat",
    ],
    "maine_coon": [
        "Maine Coon cat breed photo",
        "Maine Coon fluffy long hair cat",
        "Maine Coon kitten portrait",
    ],
}

TARGET_PER_BREED = 200
MIN_SIZE = (160, 160)


def is_valid_image(path: Path) -> bool:
    try:
        img = Image.open(path)
        img.verify()
        if img.size[0] < MIN_SIZE[0] or img.size[1] < MIN_SIZE[1]:
            return False
        return True
    except Exception:
        return False


def scrape_breed(breed: str, queries: list[str]) -> int:
    save_dir = RAW_DIR / breed
    save_dir.mkdir(parents=True, exist_ok=True)

    per_query = TARGET_PER_BREED // len(queries) + 20  # buffer

    for i, query in enumerate(queries):
        print(f"  [{i+1}/{len(queries)}] Query: {query}")
        tmp_dir = save_dir / f"_tmp_{i}"
        tmp_dir.mkdir(exist_ok=True)

        try:
            crawler = BingImageCrawler(
                storage={"root_dir": str(tmp_dir)},
                feeder_threads=1,
                parser_threads=2,
                downloader_threads=4,
                log_level=40,  # ERROR only
            )
            crawler.crawl(
                keyword=query,
                max_num=per_query,
                min_size=MIN_SIZE,
                filters={"type": "photo"},
            )
        except Exception as e:
            print(f"  Warning: crawl error — {e}")

        # Move valid images to breed dir
        existing = len(list(save_dir.glob("*.jpg"))) + len(list(save_dir.glob("*.jpeg"))) + len(list(save_dir.glob("*.png")))
        for f in tmp_dir.iterdir():
            if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                if is_valid_image(f):
                    dest = save_dir / f"{breed}_{existing:04d}{f.suffix.lower()}"
                    shutil.move(str(f), dest)
                    existing += 1
        shutil.rmtree(tmp_dir, ignore_errors=True)

        if existing >= TARGET_PER_BREED:
            break

    # Remove excess
    all_imgs = sorted(save_dir.glob("*"))
    valid = [p for p in all_imgs if is_valid_image(p)]
    for p in valid[TARGET_PER_BREED:]:
        p.unlink()

    final_count = len([p for p in save_dir.glob("*") if p.is_file()])
    print(f"  => {breed}: {final_count} images saved")
    return final_count


def main():
    print(f"Scraping {len(BREED_QUERIES)} breeds → {RAW_DIR}\n")
    total = 0
    for breed, queries in BREED_QUERIES.items():
        print(f"\n[{breed}]")
        total += scrape_breed(breed, queries)
    print(f"\nTotal images: {total}")


if __name__ == "__main__":
    main()
