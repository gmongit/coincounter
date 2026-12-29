"""Figures for the corrected report: confusion matrices of runs/eval/testset_berichtigt and photo figures.

Run from the project root:  .venv/Scripts/python.exe -m report.make_figures
The photo figures need datasets/testset and the trained weights.
"""
import json
from pathlib import Path

import cv2 as cv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from coincounter import classic_detect as cd
from coincounter import pipeline as P
from coincounter.evaluation import iou, read_labels

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "Grafiken" / "figures"
PHOTOS = OUT.parent / "Bilder"
TEST = ROOT / "datasets" / "testset"
GREEN, RED, ORANGE, BLUE = (60, 200, 60), (40, 40, 230), (0, 155, 244), (230, 120, 20)  # BGR
FONT = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
CLASSES = ["1c", "2c", "5c", "10c", "20c", "50c", "1€", "2€"]
TITLES = {"A": "(a) Variant A", "B": "(b) Variant B", "C": "(c) Variant C",
          "classic+cnn": "(d) Classical detection + CNN"}

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 9, "pdf.fonttype": 42})


def confusion_grid(run, out):
    res = json.loads((ROOT / "runs/eval" / run / "results.json").read_text())["results"]
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 6.3), constrained_layout=True)
    for ax, (key, title) in zip(axes.flat, TITLES.items()):
        m = np.array(res[key]["confusion"], dtype=float)
        share = m / m.sum(axis=1, keepdims=True)  # row = true class
        im = ax.imshow(share, cmap="Greys", vmin=0, vmax=1)
        for i in range(8):
            for j in range(8):
                if m[i, j]:
                    ax.text(j, i, int(m[i, j]), ha="center", va="center", fontsize=7,
                            color="white" if share[i, j] > 0.5 else "black")
        ax.set_xticks(range(8), CLASSES, fontsize=7)
        ax.set_yticks(range(8), CLASSES, fontsize=7)
        ax.set_xlabel("predicted class")
        ax.set_ylabel("true class")
        ax.set_title(title, fontsize=9)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, location="right")
    cb.set_label("share of the true class")
    fig.savefig(OUT / out)


def load(n):
    return cv.imread(str(TEST / "images" / f"test_{n}.jpg")), read_labels(TEST / "labels" / f"test_{n}.txt")


def write(img, text, xy, size, color=(255, 255, 255), anchor="la"):
    """White or coloured text with a dark outline, grey text without. PIL instead of cv.putText, which has no euro or degree sign."""
    pil = Image.fromarray(img[..., ::-1])
    outline = 0 if color == (60, 60, 60) else max(1, size // 12)
    ImageDraw.Draw(pil).text(xy, text, font=ImageFont.truetype(FONT, size), fill=color[::-1], anchor=anchor,
                             stroke_width=outline, stroke_fill=(0, 0, 0))
    return np.array(pil)[..., ::-1].copy()


def grid(tiles, columns, gap=6):
    tiles = [cv.copyMakeBorder(t, gap, gap, gap, gap, cv.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    return np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)])


def save(name, img):
    cv.imwrite(str(PHOTOS / name), img, [cv.IMWRITE_JPEG_QUALITY, 92])


def corners(box, W, H):
    return (int((box.cx - box.w / 2) * W), int((box.cy - box.h / 2) * H),
            int((box.cx + box.w / 2) * W), int((box.cy + box.h / 2) * H))


def testset():
    """Example photos, all in portrait format and without distortion."""
    picks = [("003", "light"), ("013", "checkered + flash"), ("037", "leather, angled\n+ flash"),
             ("059", "pink wood"), ("066", "light wood +\nforeign coins"), ("045", "single coin")]
    tiles = []
    for n, name in picks:
        img, _ = load(n)
        assert img.shape[0] * 3 == img.shape[1] * 4, n
        tile = cv.resize(img, (540, 720), interpolation=cv.INTER_AREA)
        tiles.append(write(tile, name, (18, 645 - 47 * name.count("\n")), 40))
    save("testset_berichtigt.jpg", grid(tiles, 3))


def classic_steps():
    img, L = load("012")
    scale = cd.WORK_SIZE / max(img.shape[:2])
    small = cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    gray = cd.to_gray(small)
    edges = cv.cvtColor(cv.Canny(gray, *cd.CANNY), cv.COLOR_GRAY2BGR)
    cands = cd.detect_hough_alt(gray, 35, 135, param2=0.4)
    final = cd.select_circles(cands, cd.edge_support(gray, cands), cd.MIN_CONF["alt"])
    kept = {tuple(round(v) for v in c[:3]) for c in final}
    hough, result = small.copy(), small.copy()
    for c in cands:
        cv.circle(hough, (int(c[0]), int(c[1])), int(c[2]), GREEN if tuple(round(v) for v in c[:3]) in kept else RED, 3)
    for x, y, r, _ in final:
        cv.circle(result, (int(x), int(y)), int(r), GREEN, 3)
    for x, y, r, s in final:
        result = write(result, f"{s:.2f}", (int(x), int(y)), 30, anchor="mm")
    H, W = small.shape[:2]
    boxes = np.array([corners(b, W, H) for b in L])
    x0, y0 = np.maximum(boxes[:, :2].min(axis=0) - 35, 0)
    x1, y1 = boxes[:, 2:].max(axis=0) + 35
    tiles = []
    for t, name in zip([small, edges, hough, result], ["(a) photo", "(b) Canny edges", "(c) candidates", "(d) result"]):
        t = cv.copyMakeBorder(t[y0:y1, x0:x1], 50, 0, 0, 0, cv.BORDER_CONSTANT, value=(255, 255, 255))
        tiles.append(write(t, name, (4, 6), 34, (60, 60, 60)))
    save("classic_steps_berichtigt.jpg", grid(tiles, 2))


def features():
    """Measurement regions of the colour classifier: centre (< 0.6 r) and outer ring (0.8 to 0.93 r)."""
    img, L = load("001")
    H, W = img.shape[:2]
    tiles = []
    for name in ["1c", "20c", "1€", "2€"]:
        b = next(b for b in L if CLASSES[b.cls] == name)
        r = max(b.w * W, b.h * H) / 2
        s = int(r * 1.15)
        x, y = int(b.cx * W), int(b.cy * H)
        t = cv.resize(img[y - s:y + s, x - s:x + s], (240, 240))
        for share, color, width in [(0.6, ORANGE, 3), (0.8, BLUE, 2), (0.93, BLUE, 2)]:
            cv.circle(t, (120, 120), int(share * r * 120 / s), color, width, cv.LINE_AA)
        t = cv.copyMakeBorder(t, 0, 44, 0, 0, cv.BORDER_CONSTANT, value=(255, 255, 255))
        tiles.append(write(t, name, (120, 262), 30, (60, 60, 60), "mm"))
    save("features_berichtigt.jpg", grid(tiles, 4, 8))


def rot90():
    img, L = load("005")
    H, W = img.shape[:2]
    b = next(b for b in L if CLASSES[b.cls] == "20c")
    s, x, y = int(max(b.w * W, b.h * H) * 0.6), int(b.cx * W), int(b.cy * H)
    crop = cv.resize(img[y - s:y + s, x - s:x + s], (220, 220))
    mirrored = cv.flip(crop, 1)
    cv.line(mirrored, (15, 15), (205, 205), RED, 6)
    cv.line(mirrored, (205, 15), (15, 205), RED, 6)
    tiles = []
    for t, name in [(crop, "0°"), (cv.rotate(crop, cv.ROTATE_90_CLOCKWISE), "90°"), (cv.rotate(crop, cv.ROTATE_180), "180°"),
                    (cv.rotate(crop, cv.ROTATE_90_COUNTERCLOCKWISE), "270°"), (mirrored, "mirrored")]:
        t = cv.copyMakeBorder(t, 0, 46, 0, 0, cv.BORDER_CONSTANT, value=(255, 255, 255))
        tiles.append(write(t, name, (110, 243), 28, (60, 60, 60), "mm"))
    save("rot90_berichtigt.jpg", grid(tiles, 5, 8))


def tree_before_after():
    """The three photos with the most false detections: B (top), B2 (bottom)."""
    rows = []
    for variant in ("B", "B2"):
        pipeline = P.Pipeline(*P.VARIANTS[variant])
        for n in ("033", "034", "037"):
            img, L = load(n)
            H, W = img.shape[:2]
            coins = pipeline.run(img)
            false = [max(iou(c, g) for g in L) < 0.5 for c in coins]
            for c, wrong in zip(coins, false):
                x0, y0, x1, y1 = corners(c, W, H)
                cv.rectangle(img, (x0, y0), (x1, y1), RED if wrong else GREEN, 4)
            for c, wrong in zip(coins, false):
                x0, y0, x1, y1 = corners(c, W, H)
                img = write(img, CLASSES[c.cls], ((x0 + x1) // 2, (y0 + y1) // 2), 36, (150, 150, 255) if wrong else (255, 255, 255), "mm")
            print(variant, n, "coins", len(coins), "false", sum(false))
            rows.append(img[:int(0.83 * H)])
    save("tree_before_after_berichtigt.jpg", grid(rows, 3))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    # confusion_testset.pdf (original test set, run testset_final) stays as it is
    confusion_grid("testset_berichtigt", "confusion_testset_berichtigt.pdf")
    for figure in (testset, classic_steps, features, rot90, tree_before_after):
        figure()
