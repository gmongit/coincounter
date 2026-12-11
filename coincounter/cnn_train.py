"""Training and evaluation loops for the coin crop classifier.

The structure follows the PyTorch training loop from the lecture
(``train()`` / ``evaluate()`` with ``model.train()`` / ``model.eval()``):
forward pass -> loss -> ``backward()`` -> optimiser step (lecture book
pp. 14-15).

Project : coincounter - Digital Image Processing group assignment (WS 2026)
Author  : Simen Cherubin
Date    : 2026-12-11
AI usage: written with the assistance of the AI assistant Claude (Anthropic),
          reviewed and tested by the author.
"""
import json
import time

import matplotlib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from coincounter.constants import CLASS_NAMES

matplotlib.use("Agg")  # write plots to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402  (must come after use())


def compute_metrics(y_true, y_pred):
    """Accuracy and macro-averaged F1 score.

    Accuracy alone is misleading for unbalanced classes: a model that never
    predicts the rare 2c class can still reach high accuracy. Macro-F1
    averages the F1 score of every class with equal weight, so a weak class
    pulls the score down.

    Parameters
    ----------
    y_true, y_pred : array_like of int
        True and predicted class indices.

    Returns
    -------
    dict
        ``{"acc": float, "macro_f1": float}``
    """
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(range(len(CLASS_NAMES))),
                                   average="macro", zero_division=0)),
    }


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Run one pass over a data loader, with training if an optimiser is given.

    Parameters
    ----------
    model : torch.nn.Module
        Network that returns logits.
    loader : torch.utils.data.DataLoader
        Batches of ``(images, labels)``.
    criterion : torch.nn.Module
        Loss function, e.g. ``nn.CrossEntropyLoss``.
    device : torch.device
        Where to run the computation.
    optimizer : torch.optim.Optimizer, optional
        If given, weights are updated (training); otherwise the model runs
        in eval mode without gradients (validation / test).

    Returns
    -------
    dict
        Mean loss, accuracy and macro-F1 of the pass.
    """
    training = optimizer is not None
    # train(): dropout active, batch norm uses batch statistics
    # eval():  dropout off, batch norm uses its running averages
    model.train(training)
    total_loss, y_true, y_pred = 0.0, [], []

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(labels)
            y_true.extend(labels.tolist())
            y_pred.extend(logits.argmax(dim=1).tolist())

    result = compute_metrics(y_true, y_pred)
    result["loss"] = total_loss / len(y_true)
    return result


@torch.no_grad()
def predict(model, loader, device):
    """Predict class probabilities for every sample of a loader.

    Parameters
    ----------
    model : torch.nn.Module
        Trained network.
    loader : torch.utils.data.DataLoader
        Batches of ``(images, labels)``; must not be shuffled if the result
        is matched to file names.
    device : torch.device
        Where to run the computation.

    Returns
    -------
    probs : numpy.ndarray
        Softmax probabilities, shape ``(n_samples, n_classes)``.
    labels : numpy.ndarray
        True class indices, shape ``(n_samples,)``.
    """
    model.eval()
    probs, labels = [], []
    for images, batch_labels in loader:
        probs.append(torch.softmax(model(images.to(device)), dim=1).cpu())
        labels.append(batch_labels)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def fit(model, train_loader, val_loader, criterion, optimizer, device, epochs,
        out_dir, config, patience=10, history=None, log_prefix=""):
    """Train with early stopping and keep the best model on disk.

    After every epoch the model is evaluated on the validation set. The
    weights with the best validation macro-F1 are saved to ``best.pt``;
    training stops when this score has not improved for ``patience`` epochs.

    Parameters
    ----------
    model : torch.nn.Module
        Network to train.
    train_loader, val_loader : torch.utils.data.DataLoader
        Training (augmented, shuffled) and validation data.
    criterion : torch.nn.Module
        Loss function.
    optimizer : torch.optim.Optimizer
        Optimiser over the trainable parameters.
    device : torch.device
        Where to run the computation.
    epochs : int
        Maximum number of epochs.
    out_dir : pathlib.Path
        Run folder for ``best.pt`` and ``history.json``.
    config : dict
        Settings saved next to the weights (needed to rebuild the model).
    patience : int, optional
        Epochs without improvement before stopping (default 10).
    history : dict, optional
        Existing history to continue (used for the second transfer learning
        phase); a new one is created if None.
    log_prefix : str, optional
        Text printed in front of every log line, e.g. the phase name.

    Returns
    -------
    dict
        History with per-epoch lists and the best validation scores.
    """
    if history is None:
        history = {"train_loss": [], "train_acc": [], "train_macro_f1": [],
                   "val_loss": [], "val_acc": [], "val_macro_f1": [],
                   "best_val_macro_f1": -1.0, "best_epoch": -1}
    epochs_without_gain = 0

    for _ in range(epochs):
        start = time.time()
        train_res = run_epoch(model, train_loader, criterion, device, optimizer)
        val_res = run_epoch(model, val_loader, criterion, device)
        for key in ("loss", "acc", "macro_f1"):
            history[f"train_{key}"].append(train_res[key])
            history[f"val_{key}"].append(val_res[key])
        epoch = len(history["val_loss"])

        improved = val_res["macro_f1"] > history["best_val_macro_f1"]
        if improved:
            history["best_val_macro_f1"] = val_res["macro_f1"]
            history["best_val_acc"] = val_res["acc"]
            history["best_epoch"] = epoch
            torch.save({"state_dict": model.state_dict(), "config": config},
                       out_dir / "best.pt")
            epochs_without_gain = 0
        else:
            epochs_without_gain += 1

        print(f"{log_prefix}epoch {epoch:3d}  "
              f"train loss {train_res['loss']:.3f} acc {train_res['acc']:.3f}  |  "
              f"val loss {val_res['loss']:.3f} acc {val_res['acc']:.3f} "
              f"F1 {val_res['macro_f1']:.3f}  {'*' if improved else ' '} "
              f"({time.time() - start:.0f}s)", flush=True)

        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        if epochs_without_gain >= patience:
            print(f"{log_prefix}early stopping: no improvement for {patience} epochs")
            break
    return history


def plot_history(history, path, phase_boundary=None):
    """Save learning curves (loss and macro-F1 per epoch) as an image.

    Parameters
    ----------
    history : dict
        History returned by ``fit``.
    path : pathlib.Path
        Output image file.
    phase_boundary : int, optional
        Epoch where transfer learning switched from phase 1 to phase 2;
        drawn as a vertical line.
    """
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in ((axes[0], "loss", "Loss"), (axes[1], "macro_f1", "Macro-F1")):
        ax.plot(epochs, history[f"train_{key}"], label="train")
        ax.plot(epochs, history[f"val_{key}"], label="val")
        if phase_boundary:
            ax.axvline(phase_boundary + 0.5, color="gray", linestyle="--", label="unfreeze")
        ax.set_xlabel("epoch")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].axvline(history["best_epoch"], color="green", alpha=0.3)
    axes[1].axvline(history["best_epoch"], color="green", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
