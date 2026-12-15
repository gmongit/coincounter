"""Box-Vorschläge zum Labeln eines neuen Datensatzes, ohne Münzklassen.

Vereinigt YOLO (1 Klasse, niedrige Schwelle) und die klassische Detektion, damit möglichst keine
Münze fehlt. Falsche Boxen werden beim Labeln gelöscht. Die Klassen vergibt ein Mensch
(scripts/label_tool.py), damit kein getestetes Modell die Labels beeinflusst.

Schreibt <datensatz>/proposals/<bild>.txt mit 'cx cy w h' (normiert) pro Box.

Aufruf (aus dem Projekt-Root):  python -m scripts.propose_boxes datasets/testset
"""
import argparse
from pathlib import Path

import cv2 as cv

from coincounter.pipeline import YOLO_COIN_WEIGHTS, make_classic_detector, make_yolo_detector
from coincounter.evaluation import iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path, help="Ordner mit images/")
    ap.add_argument("--conf", type=float, default=0.1, help="YOLO-Schwelle (niedrig: lieber zu viele Boxen)")
    args = ap.parse_args()

    out = args.dataset / "proposals"
    out.mkdir(exist_ok=True)
    yolo = make_yolo_detector(YOLO_COIN_WEIGHTS, conf=args.conf)
    classic = make_classic_detector()
    total = 0
    for path in sorted((args.dataset / "images").glob("*.jpg")):
        img = cv.imread(str(path))
        boxes = yolo(img)
        boxes += [c for c in classic(img) if all(iou(c, b) < 0.5 for b in boxes)]
        (out / f"{path.stem}.txt").write_text("".join(f"{b.cx:.6f} {b.cy:.6f} {b.w:.6f} {b.h:.6f}\n" for b in boxes))
        total += len(boxes)
    print(f"{total} Box-Vorschläge -> {out}")


if __name__ == "__main__":
    main()
