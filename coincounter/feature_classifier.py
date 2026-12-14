"""Klassische Münz-Klassifikation über Farbe und Größe (Variante A).

1. Farbe: Median von a, b (LAB) in der Münzmitte und im Randring. Der Vergleich Mitte/Rand erkennt
   1€ und 2€. Eine Normalverteilung pro Klasse liefert die Wahrscheinlichkeiten.
2. Größe: Der Maßstab (Pixel pro mm) ist unbekannt, aber für alle Münzen im Foto derselbe. Gesucht
   wird der Maßstab, bei dem Farben und offizielle Durchmesser aller Münzen zusammen am besten passen.
   Schräge Fotos: Der Maßstab darf nach unten im Bild zunehmen (dort ist die Kamera näher).

Bekannte Schwachstelle: Bei nur einer Münze im Foto gibt es keinen Größenvergleich, dann
entscheidet allein die Farbe.

Das Farbmodell liegt in feature_model.json, neu erzeugen mit: python -m scripts.fit_features
"""
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from coincounter.constants import CLASS_DIAMETER_MM, CLASS_NAMES

MODEL_PATH = Path(__file__).with_name("feature_model.json")
DIAMETERS = np.array([CLASS_DIAMETER_MM[c] for c in CLASS_NAMES])

# Per Kreuzvalidierung auf dem Train-Split von dataset2 gewählt
SIZE_SIGMA = 0.02      # erlaubte Streuung des Durchmessers (relativ)
TILT_SIGMA = 0.3       # erlaubte Zunahme des Maßstabs (log) über die längere Bildseite
MIN_SIZE_LOGLIK = -6.0  # Untergrenze, damit ein Ausreißer nicht das ganze Foto bestimmt
COV_SHRINKAGE = 0.5    # Anteil der gemeinsamen Kovarianz (wenige Beispiele pro Klasse)


def color_features(img, coins):
    """(a, b) von Mitte und Randring pro Münze. coins: Liste (x, y, r) in Pixeln. Gibt (N, 4) zurück."""
    H, W = img.shape[:2]
    feats = []
    for x, y, r in coins:
        x0, x1 = max(int(x - r), 0), min(int(x + r) + 2, W)
        y0, y1 = max(int(y - r), 0), min(int(y + r) + 2, H)
        lab = cv.cvtColor(img[y0:y1, x0:x1].astype(np.float32) / 255, cv.COLOR_BGR2LAB)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dist = np.hypot(xx - x, yy - y) / r
        center, ring = lab[dist < 0.6], lab[(dist > 0.8) & (dist < 0.93)]
        feats.append(np.r_[np.median(center, axis=0)[1:], np.median(ring, axis=0)[1:]])
    return np.array(feats)


def fit_color_model(X, y):
    """Mittelwert und Kovarianz pro Klasse. X: (N, 4), y: Klassen-Indizes."""
    X, y = np.asarray(X), np.asarray(y)
    k = len(CLASS_NAMES)
    means = np.array([X[y == c].mean(axis=0) for c in range(k)])
    pooled = np.cov((X - means[y]).T)
    covs = np.array([(1 - COV_SHRINKAGE) * np.cov(X[y == c].T) + COV_SHRINKAGE * pooled for c in range(k)])
    return {"means": means, "covs": covs}


def save_model(model, path=MODEL_PATH):
    data = {"classes": CLASS_NAMES, **{k: v.round(4).tolist() for k, v in model.items()}}
    path.write_text(json.dumps(data, indent=1) + "\n")


def load_model(path=MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(f"Farbmodell fehlt: {path} (erzeugen mit: python -m scripts.fit_features)")
    data = json.loads(path.read_text())
    return {k: np.array(data[k]) for k in ("means", "covs")}


def color_loglik(model, X):
    """Log-Likelihood pro Münze und Klasse, (N, 8)."""
    out = []
    for mean, cov in zip(model["means"], model["covs"]):
        d = X - mean
        out.append(-0.5 * (np.einsum("ij,jk,ik->i", d, np.linalg.inv(cov), d) + np.linalg.slogdet(cov)[1]))
    return np.stack(out, axis=1)


def add_size(loglik, diameters, y):
    """Addiert die Größen-Log-Likelihood beim besten Maßstab. diameters in Pixeln, y = Höhe im Bild (0..1)."""
    if len(diameters) < 2:
        return loglik
    d = np.log(np.asarray(diameters, dtype=float))
    y = np.asarray(y) - np.mean(y)
    scales = np.linspace(d.min() - np.log(30), d.max() - np.log(15), 240)[:, None, None, None]
    tilts = np.linspace(0, 1, 21)[None, :, None, None]
    # Achsen: Maßstab, Neigung, Münze, Klasse
    z = (d[:, None] - scales - tilts * y[:, None] - np.log(DIAMETERS)) / SIZE_SIGMA
    total = loglik + np.maximum(-0.5 * z**2, MIN_SIZE_LOGLIK)
    score = np.logaddexp.reduce(total, axis=3).sum(axis=2) - 0.5 * (tilts[..., 0, 0] / TILT_SIGMA) ** 2
    s, t = np.unravel_index(score.argmax(), score.shape)
    return total[s, t]


def classify_coins(img, coins, model):
    """Klassen-Index und Wahrscheinlichkeit pro Münze. img: BGR uint8, coins: Liste (x, y, r) in Pixeln."""
    if not coins:
        return []
    loglik = color_loglik(model, color_features(img, coins))
    loglik = add_size(loglik, [2 * r for _, _, r in coins], [y / max(img.shape[:2]) for _, y, _ in coins])
    prob = np.exp(loglik - np.logaddexp.reduce(loglik, axis=1, keepdims=True))
    return [(int(p.argmax()), float(p.max())) for p in prob]
