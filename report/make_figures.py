"""Figures for the report, from runs/eval/testset_final/results.json.

Run from the project root:  .venv/Scripts/python.exe report/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "Grafiken" / "figures"
CLASSES = ["1c", "2c", "5c", "10c", "20c", "50c", "1€", "2€"]
TITLES = {"A": "(a) Variant A", "B": "(b) Variant B", "C": "(c) Variant C",
          "classic+cnn": "(d) Classical detection + CNN"}

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 9, "pdf.fonttype": 42})


def confusion_grid():
    res = json.loads((ROOT / "runs/eval/testset_final/results.json").read_text())["results"]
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
    fig.savefig(OUT / "confusion_testset.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    confusion_grid()
