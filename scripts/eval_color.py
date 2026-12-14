"""Misst, wie gut sich Münzfarben nach verschiedenen Preprocessing-Varianten trennen lassen.

Für jede gelabelte Münze in dataset2 wird die mittlere Farbe (a, b in LAB, 0 = grau) aus der
inneren Münzfläche gemessen. Pro Variante wird ausgegeben:
  - mittleres (a, b) für Kupfer (1/2/5 ct), Gold (10/20/50 ct) und Bimetall (1/2 €)
  - Trennung Kupfer/Gold: Abstand der Gruppenmittel / gepoolte Streuung (größer = besser)

Varianten:
  raw       kein Preprocessing
  wb        Gray-World auf dem ganzen Bild
  clahe     nur CLAHE auf L
  wb+clahe  preprocess(wb=True), also die volle Pipeline
  wb_bg     Gray-World, Referenz nur Hintergrund (Pixel außerhalb der Label-Boxen)
  wb_crop   Gray-World pro Münzausschnitt (Negativbeispiel: zerstört die Farbe)

Aufruf (aus dem Projekt-Root):
  python -m scripts.eval_color [--split all|train|val] [--inner 0.6] [--per-class]
"""
import argparse
from collections import defaultdict

import cv2 as cv
import numpy as np

from coincounter.constants import CLASS_NAMES, DATASETS
from coincounter.pre_processor import clahe_l, preprocess, white_balance

DS = DATASETS / "dataset2"
GROUPS = {
    "Kupfer": ["1c", "2c", "5c"],
    "Gold": ["10c", "20c", "50c"],
    "Bimetall": ["1e", "2e"],
}


def image_paths(split):
    names = ["train", "val"] if split == "all" else [split]
    paths = []
    for name in names:
        for line in (DS / f"{name}.txt").read_text().splitlines():
            if line.strip():
                paths.append(DS / line.strip())
    return sorted(paths)


def read_boxes(img_path, W, H):
    """YOLO-Labels -> Liste (klasse, cx, cy, w, h) in Pixeln."""
    boxes = []
    for line in (DS / "labels" / f"{img_path.stem}.txt").read_text().splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = line.split()
        boxes.append((CLASS_NAMES[int(c)], float(x) * W, float(y) * H, float(w) * W, float(h) * H))
    return boxes


def inner_crop(img, cx, cy, w, h, frac):
    """Quadrat um den Münzmittelpunkt, Kantenlänge = frac * Durchmesser (ohne Rand/Hintergrund)."""
    r = max(1, int(min(w, h) * frac / 2))
    H, W = img.shape[:2]
    return img[max(int(cy) - r, 0):min(int(cy) + r, H), max(int(cx) - r, 0):min(int(cx) + r, W)]


def mean_ab(patch):
    lab = cv.cvtColor(patch, cv.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float64)
    return lab[:, 1:].mean(axis=0) - 128.0


def white_balance_masked(img, mask):
    """Gray-World, Mittelwerte nur aus den Pixeln mit mask == True."""
    f = img.astype(np.float32)
    means = f[mask].mean(axis=0)
    gain = means.mean() / np.maximum(means, 1e-6)
    return np.clip(f * gain, 0, 255).astype(np.uint8)


def separation(a, b):
    a, b = np.asarray(a), np.asarray(b)
    pooled = np.sqrt((a.var(axis=0).sum() + b.var(axis=0).sum()) / 2)
    return np.linalg.norm(a.mean(axis=0) - b.mean(axis=0)) / max(pooled, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["all", "train", "val"], default="all")
    ap.add_argument("--inner", type=float, default=0.6,
                    help="Anteil des Durchmessers, der für die Farbmessung genutzt wird")
    ap.add_argument("--per-class", action="store_true", help="zusätzlich (a, b) pro Münzklasse ausgeben")
    args = ap.parse_args()

    variants = ["raw", "wb", "clahe", "wb+clahe", "wb_bg", "wb_crop"]
    feats = {v: defaultdict(list) for v in variants}

    paths = image_paths(args.split)
    for p in paths:
        img = cv.imread(str(p))
        if img is None:
            raise FileNotFoundError(p)
        H, W = img.shape[:2]
        boxes = read_boxes(p, W, H)

        bg = np.ones((H, W), bool)
        for _, cx, cy, w, h in boxes:
            bg[max(int(cy - h / 2), 0):int(cy + h / 2), max(int(cx - w / 2), 0):int(cx + w / 2)] = False

        imgs = {
            "raw": img,
            "wb": white_balance(img),
            "clahe": clahe_l(img),
            "wb+clahe": preprocess(img, wb=True),
            "wb_bg": white_balance_masked(img, bg) if bg.any() else white_balance(img),
        }
        for cls, cx, cy, w, h in boxes:
            for v, im in imgs.items():
                feats[v][cls].append(mean_ab(inner_crop(im, cx, cy, w, h, args.inner)))
            feats["wb_crop"][cls].append(mean_ab(white_balance(inner_crop(img, cx, cy, w, h, args.inner))))

    n_coins = sum(len(x) for x in feats["raw"].values())
    print(f"dataset2, split={args.split}: {len(paths)} Bilder, {n_coins} Münzen, inner={args.inner}\n")

    header = f"{'Variante':10s}" + "".join(f"{g + ' (a, b)':>20s}" for g in GROUPS) + f"{'Trennung K/G':>15s}"
    print(header)
    print("-" * len(header))
    for v in variants:
        row = f"{v:10s}"
        group_vals = {}
        for g, classes in GROUPS.items():
            vals = [x for c in classes for x in feats[v][c]]
            group_vals[g] = vals
            if vals:
                m = np.mean(vals, axis=0)
                row += f"{m[0]:+9.1f}, {m[1]:+6.1f}    "
            else:
                row += f"{'-':>20s}"
        row += f"{separation(group_vals['Kupfer'], group_vals['Gold']):15.2f}"
        print(row)

    if args.per_class:
        print("\n(a, b) pro Klasse:")
        print(f"{'Variante':10s}" + "".join(f"{c:>14s}" for c in CLASS_NAMES))
        for v in variants:
            row = f"{v:10s}"
            for c in CLASS_NAMES:
                if feats[v][c]:
                    m = np.mean(feats[v][c], axis=0)
                    row += f"{m[0]:+6.1f},{m[1]:+6.1f} "
                else:
                    row += f"{'-':>14s}"
            print(row)


if __name__ == "__main__":
    main()
