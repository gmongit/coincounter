"""Cut coin crops from dataset2 *after* preprocessing the full image.

``prepare_dataset2`` cuts crops from the raw photos. For the CNN we also need
crops from preprocessed photos. The preprocessing is CLAHE only (``wb=False``,
same as ``pre="clahe"`` in the pipeline): Gray-World white balance reduces the
copper/gold separation on dataset2 (see ``scripts/eval_color.py``). CLAHE runs
on the whole photo, because its tiles depend on the image it is applied to and
the pipeline also preprocesses the whole photo.

The image split is read from ``datasets/dataset2/{train,val}.txt`` (written by
``prepare_dataset2``), so YOLO and the CNN always use identical images.

Output: ``data/crops/dataset2_pp/{train,val}/<class>/<image>_<i>.jpg``

Usage (from the project root, after ``python -m scripts.prepare_dataset2``)::

    python -m scripts.prepare_cnn_crops [--margin 0.1]

Project : coincounter - Digital Image Processing group assignment (WS 2026)
Author  : Simen Cherubin
Date    : 2026-12-11
AI usage: implementation and debugging assisted by Claude (Anthropic);
          design decisions, review and testing by the author.
"""
import argparse
import shutil
from collections import Counter

import cv2

from coincounter.constants import CLASS_NAMES, DATA_OUT, DATASETS
from coincounter.crops import square_crop
from coincounter.pre_processor import preprocess
from scripts.prepare_dataset2 import read_labels

DS = DATASETS / "dataset2"


def read_split(name):
    """Return the image paths listed in a split file of dataset2.

    Parameters
    ----------
    name : str
        Split name, ``"train"`` or ``"val"``.

    Returns
    -------
    list of pathlib.Path
        Absolute image paths in the order of the split file.
    """
    split_file = DS / f"{name}.txt"
    if not split_file.exists():
        raise SystemExit(f"{split_file} missing - run 'python -m scripts.prepare_dataset2' first")
    lines = split_file.read_text().split()
    return [(DS / line).resolve() for line in lines]


def main():
    """Preprocess every dataset2 photo and save one crop per labelled coin."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--margin", type=float, default=0.1,
                        help="border around the box, relative to the box size")
    args = parser.parse_args()

    out_root = DATA_OUT / "crops" / "dataset2_pp"
    if out_root.exists():
        shutil.rmtree(out_root)

    for split in ("train", "val"):
        counts = Counter()
        images = read_split(split)
        for img_path in images:
            img = cv2.imread(str(img_path))
            if img is None:
                raise SystemExit(f"Cannot read image: {img_path}")

            # Preprocess the FULL photo first, then cut the coins out of it
            img = preprocess(img, wb=False)

            labels = read_labels(DS / "labels" / f"{img_path.stem}.txt")
            for i, (cls, x, y, w, h) in enumerate(labels):
                name = CLASS_NAMES[cls]
                out_dir = out_root / split / name
                out_dir.mkdir(parents=True, exist_ok=True)
                crop = square_crop(img, x, y, w, h, args.margin)
                cv2.imwrite(str(out_dir / f"{img_path.stem}_{i}.jpg"), crop,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                counts[name] += 1
        print(f"{split:5s}: {len(images):3d} images, {sum(counts.values()):3d} coins  "
              + "  ".join(f"{c}={counts[c]}" for c in CLASS_NAMES))

    print(f"\nCrops -> {out_root}")


if __name__ == "__main__":
    main()
