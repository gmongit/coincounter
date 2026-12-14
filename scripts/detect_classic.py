"""Klassische Münz-Detektion auf Bildern ausführen und im YOLO-Format speichern.

Schreibt nach runs/classic/<name>/ die Bilder mit eingezeichneten Kreisen und
labels/<bild>.txt mit 'cls cx cy w h conf' pro Münze.

Aufruf (aus dem Projekt-Root):
    python -m scripts.detect_classic --source <Bild/Ordner/Bildliste.txt> [--method alt|hough_arcs] [--name predict]
"""
import argparse
from pathlib import Path

import cv2 as cv

from coincounter.classic_detect import MIN_CONF, detect_coins, draw_circles, to_yolo_lines
from coincounter.constants import ROOT

RUNS = ROOT / "runs" / "classic"
SUFFIXES = {".jpg", ".jpeg", ".png"}


def find_images(source):
    if source.is_dir():
        return sorted(p for p in source.iterdir() if p.suffix.lower() in SUFFIXES)
    if source.suffix == ".txt":  # z. B. datasets/dataset2/val.txt, Pfade relativ zur Liste
        return [source.parent / line.strip() for line in source.read_text().splitlines() if line.strip()]
    return [source]


def main():
    ap = argparse.ArgumentParser(description="Klassische Münz-Detektion")
    ap.add_argument("--source", type=Path, required=True, help="Bild, Ordner oder .txt-Liste")
    ap.add_argument("--method", choices=list(MIN_CONF), default="alt")
    ap.add_argument("--name", default="predict", help="Ausgabeordner unter runs/classic/")
    args = ap.parse_args()

    out_dir = RUNS / args.name
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    images = find_images(args.source)
    total = 0
    for path in images:
        img = cv.imread(str(path))
        if img is None:
            raise SystemExit(f"Kann Bild nicht lesen: {path}")
        circles = detect_coins(img, method=args.method, with_conf=True)
        total += len(circles)
        H, W = img.shape[:2]
        lines = to_yolo_lines(circles, W, H)
        (out_dir / "labels" / f"{path.stem}.txt").write_text("".join(f"{line}\n" for line in lines))
        cv.imwrite(str(out_dir / f"{path.stem}.jpg"), draw_circles(img, circles))
        print(f"{path.name}: {len(circles)}")
    print(f"{len(images)} Bilder, {total} Kreise -> {out_dir}")


if __name__ == "__main__":
    main()
