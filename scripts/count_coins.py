"""Bestimmt den Gesamtbetrag der Münzen auf einem oder mehreren Fotos.

Aufruf (aus dem Projekt-Root):
    python -m scripts.count_coins <Bild/Ordner> --variant B
    python -m scripts.count_coins <Bild/Ordner> --detector classic --classifier cnn   # gekreuzt
    python -m scripts.count_coins <Bild/Ordner> --detector classic                    # nur zählen

Mit --out <Ordner> werden pro Foto <name>.txt ('cls cx cy w h conf') und das beschriftete Bild gespeichert.
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2 as cv

from coincounter.constants import CLASS_NAMES
from coincounter.pipeline import PREPROCESSING, VARIANTS, Pipeline, draw_coins, total_cent

SUFFIXES = {".jpg", ".jpeg", ".png"}


def find_images(source):
    """Bild, Ordner oder .txt-Liste (Pfade relativ zur Liste, z. B. dataset2/val.txt) -> Liste von Pfaden."""
    if source.suffix == ".txt" and source.is_file():
        images = [source.parent / line.strip() for line in source.read_text().splitlines() if line.strip()]
    elif source.is_dir():
        images = sorted(p for p in source.iterdir() if p.suffix.lower() in SUFFIXES)
    else:
        images = [source] if source.is_file() else []
    if not images:
        raise SystemExit(f"Keine Bilder gefunden: {source}")
    return images


def summary(coins):
    """z. B. '3 Münzen (1x 20c, 2x 1e) = 2,20 €'"""
    text = "1 Münze" if len(coins) == 1 else f"{len(coins)} Münzen"
    cent = total_cent(coins)
    if cent is None:
        return f"{text}, Betrag unbekannt (nicht klassifiziert)"
    counts = Counter(c.name for c in coins)
    if counts:
        text += " (" + ", ".join(f"{counts[n]}x {n}" for n in CLASS_NAMES if counts[n]) + ")"
    return f"{text} = {cent // 100},{cent % 100:02d} €"


def main():
    ap = argparse.ArgumentParser(description="Gesamtbetrag von Münzen auf Fotos bestimmen")
    ap.add_argument("source", type=Path, help="Bild, Ordner oder .txt-Liste")
    ap.add_argument("--variant", choices=VARIANTS, help="A, B, B2 oder C (setzt Detektor und Klassifikator)")
    ap.add_argument("--detector", choices=["classic", "yolo", "yolo_tree", "yolo8"])
    ap.add_argument("--classifier", choices=["none", "features", "cnn", "cnn_size"],
                    help="Standard ohne --variant: none")
    ap.add_argument("--pre", choices=PREPROCESSING, default="none", help="Vorverarbeitung des ganzen Fotos")
    ap.add_argument("--conf", type=float, default=0.25, help="minimale YOLO-Konfidenz")
    ap.add_argument("--yolo-weights", type=Path)
    ap.add_argument("--cnn-weights", type=Path)
    ap.add_argument("--out", type=Path, help="Ordner für Textdateien und beschriftete Bilder")
    args = ap.parse_args()

    if bool(args.variant) == bool(args.detector):
        ap.error("Entweder --variant oder --detector angeben.")
    if args.variant and args.classifier:
        ap.error("--classifier nur zusammen mit --detector verwenden.")
    detector, classifier = VARIANTS[args.variant] if args.variant else (args.detector, args.classifier or "none")

    images = find_images(args.source)
    try:
        pipeline = Pipeline(detector, classifier, pre=args.pre, conf=args.conf,
                            yolo_weights=args.yolo_weights, cnn_weights=args.cnn_weights)
    except (FileNotFoundError, NotImplementedError, RuntimeError) as e:
        raise SystemExit(f"Variante nicht verfügbar: {e}")

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    for path in images:
        img = cv.imread(str(path))
        if img is None:
            raise SystemExit(f"Kann Bild nicht lesen: {path}")
        coins = pipeline.run(img)
        print(f"{path.name}: {summary(coins)}")
        if args.out:
            (args.out / f"{path.stem}.txt").write_text("".join(c.to_line() + "\n" for c in coins))
            cv.imwrite(str(args.out / f"{path.stem}.jpg"), draw_coins(img, coins))


if __name__ == "__main__":
    main()
