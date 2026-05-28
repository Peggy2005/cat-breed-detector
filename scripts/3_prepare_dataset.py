"""
Step 3: Split labeled data into train/val/test and generate dataset.yaml.
Output: data/dataset/{images,labels}/{train,val,test}/  +  dataset.yaml
"""
import random
import shutil
import yaml
from pathlib import Path

ROOT = Path(__file__).parent.parent
LABELED_DIR = ROOT / "data" / "labeled"
DATASET_DIR = ROOT / "data" / "dataset"

BREEDS = ["abyssinian", "tabby", "calico", "black_cat", "maine_coon"]
SPLIT = {"train": 0.70, "val": 0.20, "test": 0.10}
SEED = 42

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def prepare():
    random.seed(SEED)

    for split in SPLIT:
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    summary = {}

    for breed in BREEDS:
        img_src = LABELED_DIR / breed / "images"
        lbl_src = LABELED_DIR / breed / "labels"

        images = sorted([p for p in img_src.glob("*") if p.suffix.lower() in IMG_EXTS])
        random.shuffle(images)

        n = len(images)
        n_train = int(n * SPLIT["train"])
        n_val = int(n * SPLIT["val"])

        buckets = {
            "train": images[:n_train],
            "val": images[n_train : n_train + n_val],
            "test": images[n_train + n_val :],
        }

        counts = {}
        for split_name, imgs in buckets.items():
            copied = 0
            for img_path in imgs:
                lbl_path = lbl_src / (img_path.stem + ".txt")
                if not lbl_path.exists():
                    continue
                shutil.copy2(img_path, DATASET_DIR / "images" / split_name / img_path.name)
                shutil.copy2(lbl_path, DATASET_DIR / "labels" / split_name / (img_path.stem + ".txt"))
                copied += 1
            counts[split_name] = copied

        summary[breed] = counts
        print(f"  {breed}: train={counts['train']} val={counts['val']} test={counts['test']}")

    # dataset.yaml
    config = {
        "path": str(DATASET_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(BREEDS),
        "names": BREEDS,
    }
    yaml_path = ROOT / "dataset.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    total = sum(sum(v.values()) for v in summary.values())
    print(f"\ndataset.yaml → {yaml_path}")
    print(f"Total images in dataset: {total}")


if __name__ == "__main__":
    print(f"Preparing dataset → {DATASET_DIR}\n")
    prepare()
