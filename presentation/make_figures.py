"""Bilder für die Präsentation erzeugen (nur eigene Testfotos).

Aufruf aus dem Projekt-Root:  python -m presentation.make_figures
Schreibt nach presentation/figures/.
"""
from pathlib import Path

import cv2 as cv
import numpy as np

from coincounter import classic_detect as cd
from coincounter import pipeline as P
from coincounter.constants import CLASS_NAMES, CLASS_VALUES_CENT

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "datasets" / "testset"
OUT = Path(__file__).resolve().parent / "figures"
GREEN, RED, ORANGE = (60, 200, 60), (40, 40, 230), (0, 155, 244)   # BGR, Orange = MCI 244/155/0


def load(n):
    return cv.imread(str(TEST / "images" / f"test_{n}.jpg"))


def labels(n):
    return np.loadtxt(TEST / "labels" / f"test_{n}.txt", ndmin=2)


def put(img, text, org, scale=0.9, color=(255, 255, 255), thick=2):
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv.LINE_AA)
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv.LINE_AA)


def draw_labels(img, L, color=GREEN):
    H, W = img.shape[:2]
    for c, x, y, w, h in L:
        p1 = (int((x - w / 2) * W), int((y - h / 2) * H))
        cv.rectangle(img, p1, (int((x + w / 2) * W), int((y + h / 2) * H)), color, 3)
        put(img, CLASS_NAMES[int(c)], (p1[0], p1[1] - 8), 0.8, color)
    return img


def crop_to_content(img, L, pad=0.08):
    """Ausschnitt um alle Boxen, damit die Münzen groß zu sehen sind."""
    H, W = img.shape[:2]
    x0 = max(0, int((min(L[:, 1] - L[:, 3] / 2) - pad) * W)); x1 = min(W, int((max(L[:, 1] + L[:, 3] / 2) + pad) * W))
    y0 = max(0, int((min(L[:, 2] - L[:, 4] / 2) - pad) * H)); y1 = min(H, int((max(L[:, 2] + L[:, 4] / 2) + pad) * H))
    return img[y0:y1, x0:x1]


def fig_task():
    img, L = load("012"), labels("012")
    total = sum(CLASS_VALUES_CENT[CLASS_NAMES[int(c)]] for c in L[:, 0])
    out = crop_to_content(draw_labels(img.copy(), L), L)
    put(out, f"Total: {total / 100:.2f} EUR".replace(".", ","), (20, out.shape[0] - 25), 1.3, ORANGE, 3)
    cv.imwrite(str(OUT / "task.jpg"), out)


def fig_yolo():
    img = load("057")
    det = P.make_yolo_detector(P.YOLO_COIN_WEIGHTS)
    H, W = img.shape[:2]
    for c in det(img):
        p1 = (int((c.cx - c.w / 2) * W), int((c.cy - c.h / 2) * H))
        cv.rectangle(img, p1, (int((c.cx + c.w / 2) * W), int((c.cy + c.h / 2) * H)), ORANGE, 3)
        put(img, f"coin {c.conf:.2f}", (p1[0], p1[1] - 8), 0.7, ORANGE)
    cv.imwrite(str(OUT / "yolo.jpg"), img)


def fig_rot90():
    """Warum 90°-Drehungen statt Spiegeln: Spiegeln erzeugt Münzen, die es nicht gibt."""
    img, L = load("005"), labels("005")
    H, W = img.shape[:2]
    c, x, y, w, h = L[L[:, 0] == CLASS_NAMES.index("20c")][0]
    s = int(max(w * W, h * H) * 0.6)
    crop = cv.resize(img[int(y * H) - s:int(y * H) + s, int(x * W) - s:int(x * W) + s], (220, 220))
    tiles = [crop, cv.rotate(crop, cv.ROTATE_90_CLOCKWISE), cv.rotate(crop, cv.ROTATE_180),
             cv.rotate(crop, cv.ROTATE_90_COUNTERCLOCKWISE), cv.flip(crop, 1)]
    names = ["0", "90", "180", "270", "flip"]
    row = []
    for t, n in zip(tiles, names):
        t = cv.copyMakeBorder(t, 0, 46, 0, 0, cv.BORDER_CONSTANT, value=(255, 255, 255))
        col = RED if n == "flip" else (60, 60, 60)
        label = "mirrored" if n == "flip" else f"{n} deg"
        cv.putText(t, label, (60 if n == "flip" else 65, 255), cv.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv.LINE_AA)
        if n == "flip":
            cv.line(t, (15, 15), (205, 205), RED, 6); cv.line(t, (205, 15), (15, 205), RED, 6)
        row.append(cv.copyMakeBorder(t, 8, 8, 8, 8, cv.BORDER_CONSTANT, value=(255, 255, 255)))
    cv.imwrite(str(OUT / "rot90.jpg"), np.hstack(row))


def fig_classic_steps():
    img = load("012")
    scale = cd.WORK_SIZE / max(img.shape[:2])
    small = cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    gray = cd.to_gray(small)
    edges = cv.cvtColor(cv.Canny(gray, *cd.CANNY), cv.COLOR_GRAY2BGR)
    cands = cd.detect_hough_alt(gray, 35, 135, param2=0.4)
    conf = cd.edge_support(gray, cands)
    final = cd.select_circles(cands, conf, cd.MIN_CONF["alt"])
    kept = {(round(x), round(y), round(r)) for x, y, r, s in final}
    a, b, c = small.copy(), small.copy(), small.copy()
    for (x, y, r), s in zip(cands, conf):
        col = GREEN if (round(x), round(y), round(r)) in kept else RED
        cv.circle(b, (int(x), int(y)), int(r), col, 3)
    for x, y, r, s in final:
        cv.circle(c, (int(x), int(y)), int(r), GREEN, 3)
        put(c, f"{s:.2f}", (int(x - r), int(y - r) - 6), 0.8, GREEN)
    L = labels("012")
    H, W = small.shape[:2]
    y0 = max(0, int((min(L[:, 2] - L[:, 4] / 2) - 0.05) * H)); y1 = min(H, int((max(L[:, 2] + L[:, 4] / 2) + 0.05) * H))
    x0 = max(0, int((min(L[:, 1] - L[:, 3] / 2) - 0.05) * W)); x1 = min(W, int((max(L[:, 1] + L[:, 3] / 2) + 0.05) * W))
    tiles = []
    for t, name in zip([a, edges, b, c], ["1 photo", "2 Canny edges", "3 Hough candidates", "4 filtered"]):
        t = t[y0:y1, x0:x1].copy()
        put(t, name, (12, 38), 1.0, ORANGE, 2)
        tiles.append(cv.copyMakeBorder(t, 6, 6, 6, 6, cv.BORDER_CONSTANT, value=(255, 255, 255)))
    cv.imwrite(str(OUT / "classic_steps.jpg"), np.hstack(tiles))
    print("classic: candidates", len(cands), "kept", len(final))


def fig_features():
    """Mess-Zonen des Farbklassifikators: Mitte (< 0.6 r) und Randring (0.8-0.93 r)."""
    img, L = load("001"), labels("001")
    H, W = img.shape[:2]
    row = []
    for name in ["1c", "20c", "1e", "2e"]:
        c, x, y, w, h = L[L[:, 0] == CLASS_NAMES.index(name)][0]
        r = max(w * W, h * H) / 2
        s = int(r * 1.15)
        t = cv.resize(img[int(y * H) - s:int(y * H) + s, int(x * W) - s:int(x * W) + s], (240, 240))
        k = 240 / (2 * s); R = r * k; cxy = (120, 120)
        cv.circle(t, cxy, int(0.6 * R), ORANGE, 3, cv.LINE_AA)                 # Mitte
        cv.circle(t, cxy, int(0.8 * R), (230, 120, 20), 2, cv.LINE_AA)         # Randring innen
        cv.circle(t, cxy, int(0.93 * R), (230, 120, 20), 2, cv.LINE_AA)        # Randring außen
        t = cv.copyMakeBorder(t, 0, 44, 0, 0, cv.BORDER_CONSTANT, value=(255, 255, 255))
        cv.putText(t, name, (95 if len(name) == 2 else 85, 275), cv.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 60), 2, cv.LINE_AA)
        row.append(cv.copyMakeBorder(t, 8, 8, 8, 8, cv.BORDER_CONSTANT, value=(255, 255, 255)))
    cv.imwrite(str(OUT / "features.jpg"), np.hstack(row))


def fig_labeltool():
    """Screenshot des Label-Tools (nur rendern, nichts speichern)."""
    from scripts.label_tool import Labeler
    t = Labeler(TEST)
    t.index = 11  # test_012
    t.load()
    t.message = ""
    cv.imwrite(str(OUT / "label_tool.jpg"), t.render())


def fig_testset():
    picks = [("003", "light"), ("013", "checkered + flash"), ("039", "leather, angled"),
             ("059", "outside"), ("066", "wood + foreign coins"), ("045", "single coin")]
    tiles = []
    for n, name in picks:
        t = cv.resize(load(n), (480, 360))
        put(t, name, (12, 340), 0.9, (255, 255, 255), 2)
        tiles.append(cv.copyMakeBorder(t, 5, 5, 5, 5, cv.BORDER_CONSTANT, value=(255, 255, 255)))
    cv.imwrite(str(OUT / "testset.jpg"), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))


def fig_leather():
    img, L = load("037"), labels("037")
    det = P.make_yolo_detector(P.YOLO_COIN_WEIGHTS)
    H, W = img.shape[:2]
    gt = [((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H) for _, x, y, w, h in L]

    def iou(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    for c in det(img):
        box = ((c.cx - c.w / 2) * W, (c.cy - c.h / 2) * H, (c.cx + c.w / 2) * W, (c.cy + c.h / 2) * H)
        ok = max(iou(box, g) for g in gt) >= 0.5
        col = GREEN if ok else RED
        cv.rectangle(img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), col, 3)
        if not ok:
            put(img, f"{c.conf:.2f}", (int(box[0]) + 4, int(box[1]) + 26), 0.8, col)
    cv.imwrite(str(OUT / "leather_fp.jpg"), img[0:640])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in [fig_task, fig_yolo, fig_rot90, fig_classic_steps, fig_features, fig_labeltool, fig_testset, fig_leather]:
        f()
        print("ok", f.__name__)
