"""Cut coin crops from the Roboflow dataset "Small object detection for euro coins".

Source: https://universe.roboflow.com/hlcv2023finalproject/small-object-detection-for-euro-coins
(version 5, YOLOv8 export, licence: Public Domain). Expected under
``datasets/euro_small/{train,valid,test}/{images,labels}``.

The dataset numbers its classes alphabetically ('EUR-1-cent', 'EUR-1-euro',
'EUR-10-cent', ...). Our project uses the order of ``CLASS_NAMES``
(1c, 2c, 5c, ...), so every label is mapped by *name*, never by ID.

The ``export`` folder of the download only contains copies of test images and
is ignored. The train split holds up to three rotated copies of each photo;
all copies stay in train, and the Roboflow split guarantees that no photo
appears in two splits (checked: 0 shared originals).

Output: ``data/crops/euro_small/{train,val,test}/<class>/<image>_<i>.jpg``

Usage (from the project root)::

    python -m scripts.prepare_euro_small_crops [--margin 0.1]

Project : coincounter - Digital Image Processing group assignment (WS 2026)
Author  : Simen Cherubin
Date    : 2026-12-12
AI usage: implementation and debugging assisted by Claude (Anthropic);
          design decisions, review and testing by the author.
"""
import argparse
import re
import shutil
from collections import Counter

import cv2
import yaml

from coincounter.constants import CLASS_NAMES, DATA_OUT, DATASETS
from coincounter.crops import square_crop
from scripts.prepare_dataset2 import read_labels

DS = DATASETS / "euro_small"
# Roboflow split name -> our split name
SPLITS = {"train": "train", "valid": "val", "test": "test"}


def class_map(names):
    """Map the dataset's class IDs to our class names.

    Parameters
    ----------
    names : list of str
        Class names from the dataset's ``data.yaml``, e.g. ``"EUR-10-cent"``.

    Returns
    -------
    dict of int to str
        Dataset class ID -> entry of ``CLASS_NAMES`` (e.g. ``2 -> "10c"``).
    """
    mapping = {}
    for idx, name in enumerate(names):
        match = re.fullmatch(r"EUR-(\d+)-(cent|euro)", name)
        if match is None:
            raise SystemExit(f"Unexpected class name in data.yaml: {name}")
        ours = match.group(1) + ("c" if match.group(2) == "cent" else "e")
        if ours not in CLASS_NAMES:
            raise SystemExit(f"Class {name} -> {ours} not in CLASS_NAMES")
        mapping[idx] = ours
    if sorted(mapping.values()) != sorted(CLASS_NAMES):
        raise SystemExit(f"data.yaml does not contain all 8 classes: {names}")
    return mapping


def main():
    """Save one crop per labelled coin for every split of the dataset."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--margin", type=float, default=0.1,
                        help="border around the box, relative to the box size")
    args = parser.parse_args()

    with open(DS / "data.yaml", encoding="utf-8") as f:
        mapping = class_map(yaml.safe_load(f)["names"])
    print("class mapping:", {k: v for k, v in sorted(mapping.items())})

    out_root = DATA_OUT / "crops" / "euro_small"
    if out_root.exists():
        shutil.rmtree(out_root)

    for rf_split, split in SPLITS.items():
        counts = Counter()
        images = sorted((DS / rf_split / "images").glob("*.jpg"))
        for img_path in images:
            img = cv2.imread(str(img_path))
            if img is None:
                raise SystemExit(f"Cannot read image: {img_path}")
            label_path = DS / rf_split / "labels" / f"{img_path.stem}.txt"
            # Photos without coins have an empty (or no) label file -> no crops
            if not label_path.exists():
                continue
            for i, (cls, x, y, w, h) in enumerate(read_labels(label_path)):
                name = mapping[cls]
                out_dir = out_root / split / name
                out_dir.mkdir(parents=True, exist_ok=True)
                crop = square_crop(img, x, y, w, h, args.margin)
                cv2.imwrite(str(out_dir / f"{img_path.stem}_{i}.jpg"), crop,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                counts[name] += 1
        print(f"{split:5s}: {len(images):4d} images, {sum(counts.values()):5d} coins  "
              + "  ".join(f"{c}={counts[c]}" for c in CLASS_NAMES))

    print(f"\nCrops -> {out_root}")


if __name__ == "__main__":
    main()
