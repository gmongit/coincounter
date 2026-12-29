"""Entscheidungsbaum, der falsche YOLO-Treffer (z. B. Rauten von gestepptem Leder) verwirft.

Pro Detektion werden wenige, nachvollziehbare Merkmale gemessen. Dazu wird die Box entlang ihrer
Ellipse abgetastet (Polarbild: Zeile = Radius, Spalte = Winkel, Radius 1 = Boxrand):
    edge_round     Anteil der Winkel, deren stärkste Kante beim gleichen Radius liegt
    edge_strength  Stärke der runden Kante im Verhältnis zur übrigen Struktur
    edge_spread    Streuung des Kantenradius (Münze: klein, Raute: groß)
    color_diff     Farbabstand (a, b) zwischen innen und Umgebung
    chroma_in      Buntheit innen
    aspect         kurze / lange Boxseite

Fremdmünzen sind rund und bleiben deshalb erhalten: Der Baum trennt Münze / keine Münze, nicht die Währung.

Der Baum liegt als lesbares JSON in coin_filter_tree.json, neu erzeugen mit: python -m scripts.fit_coin_filter
"""
import json
from pathlib import Path

import cv2 as cv
import numpy as np

TREE_PATH = Path(__file__).with_name("coin_filter_tree.json")
FEATURES = ["edge_round", "edge_strength", "edge_spread", "color_diff", "chroma_in", "aspect"]

N_ANGLES = 72
RADII = np.linspace(0.5, 1.35, 35)
EDGE_RADII = (RADII[4:] + RADII[:-4]) / 2       # Radius der Differenz über 4 Schritte
EDGE_BAND = (EDGE_RADII > 0.75) & (EDGE_RADII < 1.2)  # hier wird der Münzrand gesucht
BOX_SIZE = 140  # größere Boxen werden darauf verkleinert, damit die Bildauflösung keine Rolle spielt


def coin_features(img, coins):
    """Merkmale (N, len(FEATURES)). img: BGR uint8, coins: Objekte mit normierten cx, cy, w, h."""
    return np.array([_features(img, c) for c in coins], dtype=float).reshape(-1, len(FEATURES))


def _features(img, coin):
    H, W = img.shape[:2]
    cx, cy, rx, ry = coin.cx * W, coin.cy * H, coin.w * W / 2, coin.h * H / 2

    # Ausschnitt mit Rand, bei Bedarf verkleinert
    x0, x1 = max(int(cx - 1.4 * rx), 0), min(int(cx + 1.4 * rx) + 2, W)
    y0, y1 = max(int(cy - 1.4 * ry), 0), min(int(cy + 1.4 * ry) + 2, H)
    crop = img[y0:y1, x0:x1]
    scale = min(1.0, BOX_SIZE / (2 * max(rx, ry)))
    if scale < 1:
        crop = cv.resize(crop, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    lab = cv.cvtColor(crop.astype(np.float32) / 255, cv.COLOR_BGR2LAB)

    angles = np.linspace(0, 2 * np.pi, N_ANGLES, endpoint=False)
    x = ((cx - x0 + rx * np.outer(RADII, np.cos(angles))) * scale).astype(np.float32)
    y = ((cy - y0 + ry * np.outer(RADII, np.sin(angles))) * scale).astype(np.float32)
    inside = (x >= 0) & (x <= lab.shape[1] - 1) & (y >= 0) & (y <= lab.shape[0] - 1)
    polar = cv.remap(lab, x, y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    polar = cv.GaussianBlur(polar, (1, 3), 0)

    # Kante pro Winkel; Winkel außerhalb des Fotos zählen nicht (abgeschnittene Münzen)
    edges = np.linalg.norm(polar[4:] - polar[:-4], axis=2)
    visible = inside[np.searchsorted(RADII, 1.2)].copy()  # Kopie: inside wird unten noch gebraucht
    if visible.sum() < 10:
        visible[:] = True
    peak = EDGE_RADII[EDGE_BAND][edges[EDGE_BAND].argmax(axis=0)][visible]
    profile = edges[:, visible].mean(axis=1)

    inner = np.median(polar[RADII < 0.85].reshape(-1, 3), axis=0)
    around = polar[RADII > 1.12]
    mask = inside[RADII > 1.12]
    outer = np.median(around[mask] if mask.any() else around.reshape(-1, 3), axis=0)
    return [
        np.mean(np.abs(peak - np.median(peak)) <= 0.06),
        profile[EDGE_BAND].max() / (np.median(profile) + 1),
        np.std(peak),
        np.linalg.norm(inner[1:] - outer[1:]),
        np.linalg.norm(inner[1:]),
        min(rx, ry) / max(rx, ry),
    ]


def tree_to_dict(tree, node=0):
    """Trainierter sklearn-DecisionTreeClassifier (Klassen 0/1) -> verschachteltes dict."""
    t = tree.tree_
    if t.children_left[node] == -1:
        return {"coin": bool(t.value[node][0].argmax() == 1)}
    left, right = (tree_to_dict(tree, child[node]) for child in (t.children_left, t.children_right))
    if left == right:  # Teilung ohne Einfluss auf die Entscheidung
        return left
    return {"feature": FEATURES[t.feature[node]], "threshold": round(float(t.threshold[node]), 4),
            "le": left, "gt": right}


def load_tree(path=TREE_PATH):
    if not path.exists():
        raise FileNotFoundError(f"Entscheidungsbaum fehlt: {path} (erzeugen mit: python -m scripts.fit_coin_filter)")
    return json.loads(path.read_text())


def decide(tree, features):
    """(ist_münze, pfad): pfad listet die Entscheidungen, um einen Treffer nachzuverfolgen."""
    path = []
    while "coin" not in tree:
        value = features[FEATURES.index(tree["feature"])]
        branch = "le" if value <= tree["threshold"] else "gt"
        path.append(f"{tree['feature']} {value:.3f} {'<=' if branch == 'le' else '>'} {tree['threshold']}")
        tree = tree[branch]
    return tree["coin"], path


def filter_coins(img, coins, tree):
    """Nur die Detektionen, die der Baum als Münze einstuft."""
    return [c for c, f in zip(coins, coin_features(img, coins), strict=True) if decide(tree, f)[0]]
