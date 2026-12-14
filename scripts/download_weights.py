"""Lädt die Modellgewichte aus dem GitHub Release dorthin, wo die Pipeline sie sucht.

Vorhandene Dateien bleiben unverändert (z. B. selbst trainierte Modelle), außer mit --force.

Aufruf (aus dem Projekt-Root):
    python -m scripts.download_weights                  # alle Modelle
    python -m scripts.download_weights cnn --force      # nur das CNN, vorhandene Datei ersetzen

Neue Gewichte bereitstellen: best.pt wie in WEIGHTS umbenennen und auf GitHub an ein Release mit neuem
Tag (weights-v2, ...) anhängen, dann TAG hier anpassen.
"""
import argparse
import shutil
import urllib.error
import urllib.request

from coincounter.constants import ROOT
from coincounter.pipeline import CNN_WEIGHTS, YOLO_8_WEIGHTS, YOLO_COIN_WEIGHTS

TAG = "weights-v1"
BASE_URL = "https://github.com/gmongit/coincounter/releases/download"

# Modell -> (Dateiname im Release, Zielpfad)
WEIGHTS = {
    "cnn": ("cnn_e5_resnet_all3.pt", CNN_WEIGHTS),
    "yolo": ("yolo_coin_n.pt", YOLO_COIN_WEIGHTS),
    "yolo8": ("yolo_coin8_n.pt", YOLO_8_WEIGHTS),
}


def download(url, target):
    """Lädt erst in eine .part-Datei, damit nach einem Abbruch keine halbe best.pt liegen bleibt."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=30) as response, open(part, "wb") as f:
            shutil.copyfileobj(response, f)
            expected = response.headers.get("Content-Length")
        if expected and part.stat().st_size != int(expected):
            raise OSError("Download unvollständig")
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description="Modellgewichte aus dem GitHub Release laden")
    ap.add_argument("models", nargs="*", metavar="modell", help=f"{', '.join(WEIGHTS)} (Standard: alle)")
    ap.add_argument("--tag", default=TAG, help="Release-Tag")
    ap.add_argument("--force", action="store_true", help="vorhandene Dateien ersetzen")
    args = ap.parse_args()
    unknown = set(args.models) - set(WEIGHTS)
    if unknown:
        ap.error(f"Unbekanntes Modell: {', '.join(sorted(unknown))}")

    failed = False
    for model in args.models or WEIGHTS:
        filename, target = WEIGHTS[model]
        shown = target.relative_to(ROOT)
        if target.exists() and not args.force:
            print(f"{model}: schon vorhanden, übersprungen ({shown})")
            continue
        try:
            download(f"{BASE_URL}/{args.tag}/{filename}", target)
            print(f"{model}: {target.stat().st_size / 1e6:.1f} MB -> {shown}")
        except urllib.error.HTTPError as e:
            failed = True
            reason = f"{filename} nicht im Release '{args.tag}'" if e.code == 404 else f"HTTP {e.code}"
            print(f"{model}: FEHLER, {reason}")
        except OSError as e:  # auch URLError und Timeout
            failed = True
            print(f"{model}: FEHLER, {e}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
