"""Evaluate trained coin crop classifiers.

For every run the best checkpoint is tested on

* ``dataset2 val``  - crops from real photos (main metric),
* ``coins test``    - the separate test split of kaa/coins-dataset,
* ``euro_small test`` - the test split of the Roboflow euro coin photos
  (only if ``scripts/prepare_euro_small_crops.py`` has been run).

Besides accuracy / macro-F1 the script reports the recall per class, a
confusion matrix and - the actual goal of the project - the total coin value
per photo of dataset2 val and euro_small test. The crops are cut from the ground-truth boxes, so
this measures the classifier alone, as if the detector were perfect.

Usage (from the project root)::

    python -m scripts.eval_cnn e1_small_d2 e3_resnet_all [...]

Writes ``results.json`` and ``confusion_<split>.png`` into each run folder and
prints a comparison table.

Project : coincounter - Digital Image Processing group assignment (WS 2026)
Author  : Simen Cherubin
Date    : 2026-12-11
AI usage: implementation and debugging assisted by Claude (Anthropic);
          design decisions, review and testing by the author.
"""
import argparse
import json
from collections import defaultdict

import matplotlib
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, recall_score
from torch.utils.data import DataLoader

from coincounter.cnn_data import CoinCropDataset, build_transforms, crop_roots
from coincounter.cnn_models import load_checkpoint
from coincounter.cnn_train import compute_metrics, predict
from coincounter.constants import CLASS_NAMES, CLASS_VALUES_CENT, ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VALUES = np.array([CLASS_VALUES_CENT[c] for c in CLASS_NAMES])


def photo_totals(paths, y_true, y_pred):
    """Compare true and predicted coin value per photo.

    Crop files are named ``<photo>_<i>.jpg``, so all crops of one photo
    share the prefix before the last underscore.

    Parameters
    ----------
    paths : list of pathlib.Path
        Crop file of every sample.
    y_true, y_pred : numpy.ndarray
        True and predicted class index of every sample.

    Returns
    -------
    dict
        Number of photos, share of photos with exactly correct total, mean
        absolute error in cents and the per-photo totals.
    """
    totals = defaultdict(lambda: [0, 0])
    for path, true, pred in zip(paths, y_true, y_pred):
        photo = path.stem.rsplit("_", 1)[0]
        totals[photo][0] += VALUES[true]
        totals[photo][1] += VALUES[pred]
    errors = np.array([abs(t - p) for t, p in totals.values()])
    return {
        "n_photos": len(totals),
        "exact_total_rate": float(np.mean(errors == 0)),
        "mean_abs_error_cent": float(errors.mean()),
        "per_photo": {k: {"true": int(t), "pred": int(p)} for k, (t, p) in sorted(totals.items())},
    }


def save_confusion(y_true, y_pred, title, path):
    """Save a confusion matrix image (rows = true class, columns = predicted)."""
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evaluate_split(model, config, source, split, out_dir, device):
    """Evaluate one checkpoint on one data split.

    Parameters
    ----------
    model : torch.nn.Module
        Trained network in eval mode.
    config : dict
        Training configuration (image size, crop variant).
    source, split : str
        Data source and split, see ``coincounter.cnn_data.crop_roots``.
    out_dir : pathlib.Path
        Run folder for the confusion matrix image.
    device : torch.device
        Where to run the computation.

    Returns
    -------
    dict
        Metrics of this split.
    """
    dataset = CoinCropDataset([crop_roots(source, split, config["variant"])],
                              build_transforms(config["img_size"], train=False))
    probs, y_true = predict(model, DataLoader(dataset, batch_size=64), device)
    y_pred = probs.argmax(axis=1)

    result = compute_metrics(y_true, y_pred)
    recalls = recall_score(y_true, y_pred, labels=list(range(len(CLASS_NAMES))),
                           average=None, zero_division=0)
    result["recall_per_class"] = dict(zip(CLASS_NAMES, map(float, recalls)))
    result["n"] = len(dataset)
    save_confusion(y_true, y_pred, f"{out_dir.name} - {source} {split}",
                   out_dir / f"confusion_{source}_{split}.png")
    if source in ("dataset2", "euro_small"):
        result["totals"] = photo_totals(dataset.paths, y_true, y_pred)
    return result


def main():
    """Evaluate all given runs and print a comparison table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+", help="run names in runs/cnn/")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = []
    for name in args.runs:
        out_dir = ROOT / "runs" / "cnn" / name
        model, config = load_checkpoint(out_dir / "best.pt", device)
        results = {
            "dataset2_val": evaluate_split(model, config, "dataset2", "val", out_dir, device),
            "coins_test": evaluate_split(model, config, "coins", "test", out_dir, device),
        }
        if crop_roots("euro_small", "test").exists():
            results["euro_small_test"] = evaluate_split(model, config, "euro_small", "test",
                                                        out_dir, device)
        (out_dir / "results.json").write_text(json.dumps(results, indent=2))
        d2, coins = results["dataset2_val"], results["coins_test"]
        euro = results.get("euro_small_test")
        rows.append((name, d2["acc"], d2["macro_f1"], d2["totals"]["exact_total_rate"],
                     d2["totals"]["mean_abs_error_cent"], coins["acc"], coins["macro_f1"],
                     euro["acc"] if euro else float("nan"),
                     euro["macro_f1"] if euro else float("nan"),
                     euro["totals"]["exact_total_rate"] if euro else float("nan")))
        print(f"\n{name}: recall per class (dataset2 val)")
        print("  " + "  ".join(f"{c}={r:.2f}" for c, r in d2["recall_per_class"].items()))

    print(f"\n{'run':24s} | {'d2 acc':>6s} {'d2 F1':>6s} {'exact':>6s} {'MAE ct':>6s} "
          f"| {'coins acc':>9s} {'coins F1':>8s} | {'euro acc':>8s} {'euro F1':>7s} "
          f"{'exact':>6s}")
    for name, acc, f1, exact, mae, c_acc, c_f1, e_acc, e_f1, e_exact in rows:
        print(f"{name:24s} | {acc:6.3f} {f1:6.3f} {exact:6.2f} {mae:6.1f} "
              f"| {c_acc:9.3f} {c_f1:8.3f} | {e_acc:8.3f} {e_f1:7.3f} {e_exact:6.2f}")

if __name__ == "__main__":
    main()
