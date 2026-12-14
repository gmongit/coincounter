"""Lernt das Farbmodell des klassischen Klassifikators und wertet es aus.

Gelernt wird nur auf dem Train-Split von dataset2, ausgewertet auf dem Val-Split mit den Label-Boxen
(also nur die Klassifikation, ohne Detektionsfehler).

Aufruf (aus dem Projekt-Root):  python -m scripts.fit_features
"""
import cv2 as cv
import numpy as np

from coincounter.constants import CLASS_NAMES, CLASS_VALUES_CENT
from coincounter.feature_classifier import (MODEL_PATH, classify_coins, color_features, fit_color_model,
                                            load_model, save_model)
from scripts.eval_color import image_paths, read_boxes

VALUES = np.array([CLASS_VALUES_CENT[c] for c in CLASS_NAMES])


def load_split(split):
    """Pro Foto (Bild, Kreise (x, y, r), Klassen-Indizes)."""
    data = []
    for path in image_paths(split):
        img = cv.imread(str(path))
        if img is None:
            raise FileNotFoundError(path)
        H, W = img.shape[:2]
        boxes = read_boxes(path, W, H)
        data.append((img, [(x, y, max(w, h) / 2) for _, x, y, w, h in boxes],
                     np.array([CLASS_NAMES.index(b[0]) for b in boxes])))
    return data


def evaluate(data, model):
    confusion = np.zeros((len(CLASS_NAMES),) * 2, int)
    for title, select in [("mehrere Münzen", lambda n: n > 1), ("eine Münze", lambda n: n == 1)]:
        hits = coins = exact = photos = 0
        for img, circles, truth in data:
            if not select(len(circles)):
                continue
            pred = np.array([c for c, _ in classify_coins(img, circles, model)])
            np.add.at(confusion, (truth, pred), 1)
            hits += (pred == truth).sum()
            coins += len(truth)
            exact += VALUES[pred].sum() == VALUES[truth].sum()
            photos += 1
        print(f"Fotos mit {title:15s} Klasse richtig {hits}/{coins}   Betrag exakt {exact}/{photos}")
    print("\nVerwechslungen (Zeile = wahr, Spalte = erkannt)")
    print("     " + "".join(f"{c:>5s}" for c in CLASS_NAMES))
    for name, row in zip(CLASS_NAMES, confusion):
        print(f"{name:>5s}" + "".join(f"{n:5d}" for n in row))


def main():
    train = load_split("train")
    X = np.concatenate([color_features(img, circles) for img, circles, _ in train])
    save_model(fit_color_model(X, np.concatenate([truth for *_, truth in train])))
    print(f"Farbmodell aus {len(X)} Münzen -> {MODEL_PATH}\n\nVal-Split:")
    evaluate(load_split("val"), load_model())


if __name__ == "__main__":
    main()
