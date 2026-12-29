"""Vergleicht mehrere Systeme auf denselben gelabelten Fotos.

System = A, B, B2, C  oder  <detektor>[+<klassifikator>], z. B. classic, yolo, yolo8, classic+cnn

Aufruf (aus dem Projekt-Root):
    python -m scripts.evaluate                                  # A B B2 C auf dataset2 val
    python -m scripts.evaluate --systems classic yolo classic+cnn C
    python -m scripts.evaluate --images datasets/<test>/images --name <name>  # Labels in datasets/<test>/labels

Labels im YOLO-Format mit den Klassen-IDs aus constants.CLASS_NAMES. Schreibt nach runs/eval/<name>/:
    results.json   alle Kennzahlen inkl. Verwechslungsmatrix (Zeile = wahr, Spalte = vorhergesagt)
    photos.csv     eine Zeile pro System und Foto, zum Finden der Fehlerbilder
"""
import argparse
import csv
import json
from pathlib import Path

import cv2 as cv

from coincounter.constants import CLASS_NAMES, DATASETS, ROOT
from coincounter.evaluation import evaluate_photo, read_labels, summarize
from coincounter.pipeline import PREPROCESSING, VARIANTS, Pipeline
from scripts.count_coins import find_images

DETECTORS = ["classic", "yolo", "yolo_tree", "yolo8"]
CLASSIFIERS = ["none", "features", "cnn", "cnn_size"]
PHOTO_FIELDS = ["name", "tp", "fp", "fn", "misclassified", "true_cent", "pred_cent"]


def parse_system(text):
    """'B' oder 'classic+cnn' -> (Detektor, Klassifikator)"""
    if text in VARIANTS:
        return VARIANTS[text]
    detector, _, classifier = text.partition("+")
    classifier = classifier or "none"
    if detector not in DETECTORS or classifier not in CLASSIFIERS:
        raise SystemExit(f"Unbekanntes System: {text}")
    return detector, classifier


def load_samples(source, labels_dir):
    """Liste von (Bildpfad, Label-Coins). Bricht ab, wenn ein Label fehlt."""
    samples = []
    for path in find_images(source):
        label = (labels_dir or path.parent.parent / "labels") / f"{path.stem}.txt"
        if not label.exists():
            raise SystemExit(f"Label fehlt: {label}")
        samples.append((path, read_labels(label)))
    return samples


def run_system(pipeline, samples, min_iou):
    photos = []
    for path, labels in samples:
        img = cv.imread(str(path))
        if img is None:
            raise SystemExit(f"Kann Bild nicht lesen: {path}")
        photos.append(evaluate_photo(path.name, pipeline.run(img), labels, min_iou))
    return photos


def fmt(value, spec):
    return "-" if value is None else format(value, spec)


def print_table(results):
    print(f"\n{'':14s}|{'Detektion':^23s}|{'Klasse':^8s}|{'Betrag pro Foto':^25s}|{'Fehler (Anzahl)':^29s}")
    print(f"{'System':14s}|{'Prec':>7s}{'Rec':>7s}{'F1':>7s}  |{'Acc':>7s} |{'exakt':>8s}{'MAE ct':>8s}{'Bias ct':>8s} "
          f"|{'übersehen':>10s}{'falsch+':>8s}{'Klasse':>8s}")
    print("-" * 103)
    for name, r in results.items():
        print(f"{name:14s}|{fmt(r['precision'], '7.3f'):>7s}{fmt(r['recall'], '7.3f'):>7s}{fmt(r['f1'], '7.3f'):>7s}  "
              f"|{fmt(r['class_acc'], '7.3f'):>7s} "
              f"|{fmt(r['exact_rate'], '.1%'):>8s}{fmt(r['mae_cent'], '.1f'):>8s}{fmt(r['bias_cent'], '+.1f'):>8s} "
              f"|{r['fn']:10d}{r['fp']:8d}{fmt(r['misclassified'], 'd'):>8s}")


def print_confusions(results):
    """Häufigste Verwechslungen pro System, z. B. '20c->50c: 3'."""
    for name, r in results.items():
        if not r["misclassified"]:
            continue
        pairs = [(n, CLASS_NAMES[i], CLASS_NAMES[j]) for i, row in enumerate(r["confusion"])
                 for j, n in enumerate(row) if i != j and n]
        pairs.sort(key=lambda p: -p[0])
        print(f"Verwechslungen {name} (wahr->erkannt): " + ", ".join(f"{t}->{p}: {n}" for n, t, p in pairs[:5]))


def parse_args(argv=None):
    """Kommandozeile lesen. Mit --images ist --name Pflicht, sonst würden die Val-Ergebnisse überschrieben."""
    ap = argparse.ArgumentParser(description="Varianten auf gelabelten Fotos vergleichen")
    ap.add_argument("--systems", nargs="+", default=list(VARIANTS), help="A B B2 C oder detektor[+klassifikator]")
    ap.add_argument("--images", type=Path, help="Ordner, Bild oder .txt-Liste (Standard: dataset2 val), braucht --name")
    ap.add_argument("--labels", type=Path, help="Standard: Ordner 'labels' neben dem Bilderordner")
    ap.add_argument("--iou", type=float, default=0.5, help="ab dieser Überlappung gilt eine Münze als gefunden")
    ap.add_argument("--pre", choices=PREPROCESSING, default="none")
    ap.add_argument("--conf", type=float, default=0.25, help="minimale YOLO-Konfidenz")
    ap.add_argument("--yolo-weights", type=Path, help="gilt für Detektor yolo und yolo_tree")
    ap.add_argument("--yolo8-weights", type=Path, help="gilt für Detektor yolo8")
    ap.add_argument("--cnn-weights", type=Path)
    ap.add_argument("--name", help="Ausgabeordner unter runs/eval/ (Standard: val; Pflicht mit --images)")
    args = ap.parse_args(argv)

    if args.images and not args.name:
        ap.error("Mit --images muss auch --name angegeben werden.")
    # Standardwerte erst hier, damit oben erkennbar ist, ob --images gesetzt wurde
    args.images = args.images or DATASETS / "dataset2" / "val.txt"
    args.name = args.name or "val"
    return args


def main():
    args = parse_args()
    systems = {text: parse_system(text) for text in args.systems}
    samples = load_samples(args.images, args.labels)
    print(f"{len(samples)} Fotos, {sum(len(labels) for _, labels in samples)} Münzen ({args.images})")

    results, rows = {}, []
    for name, (detector, classifier) in systems.items():
        weights = args.yolo8_weights if detector == "yolo8" else args.yolo_weights
        try:
            pipeline = Pipeline(detector, classifier, pre=args.pre, conf=args.conf,
                                yolo_weights=weights, cnn_weights=args.cnn_weights)
        except (FileNotFoundError, NotImplementedError, RuntimeError) as e:
            print(f"{name} übersprungen: {e}")
            continue
        photos = run_system(pipeline, samples, args.iou)
        results[name] = summarize(photos)
        rows += [{"system": name, **{k: p[k] for k in PHOTO_FIELDS}} for p in photos]
    if not results:
        raise SystemExit("Kein System verfügbar.")

    print_table(results)
    print_confusions(results)

    out_dir = ROOT / "runs" / "eval" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (out_dir / "results.json").write_text(
        json.dumps({"settings": settings, "classes": CLASS_NAMES, "results": results}, indent=2), encoding="utf-8")
    with open(out_dir / "photos.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, ["system", *PHOTO_FIELDS])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nDetails -> {out_dir}")


if __name__ == "__main__":
    main()
