"""Lernt den Entscheidungsbaum gegen falsche YOLO-Treffer (coincounter/coin_filter.py).

Gelernt wird nur auf dem Train-Split von dataset2, das eigene Testset wird nicht benutzt:
    Münzen        YOLO-Treffer (conf >= 0.25), die zu einem Label passen
    keine Münzen  sehr unsichere YOLO-Treffer (conf >= 0.005) neben den Münzen und zufällige Hintergrund-Boxen
Jedes Foto kommt zusätzlich künstlich gekippt vor, weil dataset2 fast nur Draufsichten enthält.
Die Tiefe wird per Kreuzvalidierung gewählt (Gruppe = Foto), der Val-Split dient nur zur Kontrolle.

Aufruf (aus dem Projekt-Root):  python -m scripts.fit_coin_filter
"""
import json

import cv2 as cv
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

from coincounter.coin_filter import FEATURES, TREE_PATH, coin_features, decide, tree_to_dict
from coincounter.evaluation import iou, read_labels
from coincounter.pipeline import YOLO_COIN_WEIGHTS, Coin, make_yolo_detector
from scripts.eval_color import image_paths

N_TILTED = 2       # gekippte Kopien pro Foto
N_BACKGROUND = 6   # zufällige Hintergrund-Boxen pro Bild
DEPTHS = [1, 2, 3, 4]


def tilt(img, labels, rng):
    """Foto aus zufälliger Richtung schräg gesehen. Label-Boxen = Hülle der abgebildeten Ellipsen."""
    H, W = img.shape[:2]
    f = max(H, W)
    a, spin, t = rng.uniform(0, 2 * np.pi), rng.uniform(-np.pi, np.pi), np.radians(rng.uniform(25, 55))
    rot = cv.Rodrigues(np.array([np.cos(a), np.sin(a), 0]) * t)[0] @ cv.Rodrigues(np.array([0, 0, spin]))[0]
    center = np.array([[1, 0, -W / 2], [0, 1, -H / 2], [0, 0, 1.0]])
    # Ebene in Entfernung f vor einer Kamera mit Brennweite f
    M = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]]) @ np.column_stack(
        [rot[:, 0], rot[:, 1], [0, 0, f]]) @ center
    out = cv.warpPerspective(img, M, (W, H), flags=cv.INTER_AREA, borderMode=cv.BORDER_REFLECT)

    phi = np.linspace(0, 2 * np.pi, 60)
    boxes = []
    for c in labels:
        pts = np.stack([(c.cx + c.w / 2 * np.cos(phi)) * W, (c.cy + c.h / 2 * np.sin(phi)) * H], axis=1)
        x, y = cv.perspectiveTransform(pts[None], M)[0].T
        x0, x1 = np.clip([x.min(), x.max()], 0, W) / W
        y0, y1 = np.clip([y.min(), y.max()], 0, H) / H
        if x1 > x0 and y1 > y0:
            boxes.append(Coin((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))
    return out, boxes


def background_box(rng, W, H):
    w = rng.uniform(0.1, 0.3) * min(W, H)
    h = w * rng.uniform(0.6, 1)
    if rng.random() < 0.5:
        w, h = h, w
    return Coin(rng.uniform(w / 2, W - w / 2) / W, rng.uniform(h / 2, H - h / 2) / H, w / W, h / H)


def collect(split, detect):
    """Merkmale X, Ziel y (1 = Münze) und Foto-Nummer pro Beispiel."""
    rng = np.random.default_rng(42)
    X, y, groups = [], [], []
    for number, path in enumerate(image_paths(split)):
        img = cv.imread(str(path))
        if img is None:
            raise FileNotFoundError(path)
        labels = read_labels(path.parent.parent / "labels" / f"{path.stem}.txt")
        for tilted in range(1 + N_TILTED):
            # Gespiegelter Rand kann ungelabelte Münzkopien zeigen: gekippt nur Münzen, keine Gegenbeispiele
            view, boxes = tilt(img, labels, rng) if tilted else (img, labels)
            H, W = view.shape[:2]
            found = detect(view)
            coins = [c for c in found if c.conf >= 0.25 and max((iou(c, b) for b in boxes), default=0) >= 0.5]
            others = []
            if not tilted:
                others = found + [background_box(rng, W, H) for _ in range(N_BACKGROUND * (1 + N_TILTED))]
                others = [c for c in others if max((iou(c, b) for b in boxes), default=0) < 0.3]
            X.append(coin_features(view, coins + others))
            y += [1] * len(coins) + [0] * len(others)
            groups += [number] * (len(coins) + len(others))
    return np.concatenate(X), np.array(y), np.array(groups)


def make_tree(depth):
    return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=10, class_weight="balanced", random_state=0)


def report(name, y, pred):
    print(f"{name}: Münzen verworfen {((pred == 0) & (y == 1)).sum()}/{(y == 1).sum()}, "
          f"Hintergrund behalten {((pred == 1) & (y == 0)).sum()}/{(y == 0).sum()}")


def main():
    detect = make_yolo_detector(YOLO_COIN_WEIGHTS, conf=0.005)
    X, y, groups = collect("train", detect)

    scores = {}
    for depth in DEPTHS:
        pred = cross_val_predict(make_tree(depth), X, y, groups=groups, cv=GroupKFold(5))
        scores[depth] = balanced_accuracy_score(y, pred)
        report(f"Kreuzvalidierung Tiefe {depth} ({scores[depth]:.4f})", y, pred)
    # kleinster Baum, der praktisch so gut ist wie der beste
    depth = min(d for d in DEPTHS if scores[d] >= max(scores.values()) - 0.002)

    tree = tree_to_dict(make_tree(depth).fit(X, y))
    TREE_PATH.write_text(json.dumps(tree, indent=1) + "\n")
    print(f"Tiefe {depth}, Merkmale {FEATURES} -> {TREE_PATH}\n{json.dumps(tree, indent=1)}")

    X, y, _ = collect("val", detect)
    report("Val-Split", y, np.array([decide(tree, f)[0] for f in X]).astype(int))


if __name__ == "__main__":
    main()
