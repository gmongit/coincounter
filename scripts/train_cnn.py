"""Train a CNN that classifies single coin crops into the 8 euro coin classes.

Validation uses the dataset2 validation crops by default, because those come
from real photos like the ones the final system has to handle. With
``--val-sources dataset2 euro_small`` the Roboflow validation crops are added:
dataset2 val alone (73 crops) is already at 100 % for good models and can no
longer tell them apart (early stopping would then pick an arbitrary epoch).

Examples (from the project root)::

    # small CNN from scratch, dataset2 only, raw crops
    python -m scripts.train_cnn --model small --train-sources dataset2 --name e1_small_d2

    # ResNet-18 transfer learning, both data sets, preprocessed dataset2 crops
    python -m scripts.train_cnn --model resnet18 --train-sources dataset2 coins \\
        --variant pp --name e4_resnet_pp

Results go to ``runs/cnn/<name>/``: ``best.pt`` (weights + config),
``history.json``, ``curves.png`` and ``config.json``.

Project : coincounter - Digital Image Processing group assignment (WS 2026)
Author  : Simen Cherubin
Date    : 2026-12-11
AI usage: implementation and debugging assisted by Claude (Anthropic);
          design decisions, review and testing by the author.
"""
import argparse
import json
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from coincounter.cnn_data import CoinCropDataset, build_transforms, class_weights, crop_roots
from coincounter.cnn_models import build_model, count_parameters, set_backbone_trainable
from coincounter.cnn_train import fit, plot_history
from coincounter.constants import CLASS_NAMES, ROOT


def set_seed(seed):
    """Seed all random number generators for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args():
    """Read the command line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=["small", "resnet18"], default="small")
    parser.add_argument("--train-sources", nargs="+", choices=["dataset2", "coins", "euro_small"],
                        default=["dataset2"], help="data sets used for training")
    parser.add_argument("--val-sources", nargs="+", choices=["dataset2", "euro_small"],
                        default=["dataset2"], help="data sets used for validation")
    parser.add_argument("--variant", choices=["raw", "pp"], default="raw",
                        help="dataset2 crops from raw or preprocessed photos")
    parser.add_argument("--img-size", type=int, default=None,
                        help="input size in px (default: 96 small, 160 resnet18)")
    parser.add_argument("--epochs", type=int, default=60,
                        help="max epochs (resnet18: phase 2, after --freeze-epochs)")
    parser.add_argument("--freeze-epochs", type=int, default=5,
                        help="resnet18 only: epochs with frozen backbone (phase 1)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--no-class-weights", action="store_true",
                        help="plain cross-entropy instead of class-weighted loss")
    parser.add_argument("--workers", type=int, default=0,
                        help="DataLoader worker processes that prepare/augment the "
                             "next batches in parallel (0 = in the main process)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", required=True, help="run folder name in runs/cnn/")
    return parser.parse_args()


def main():
    """Build data, model and optimiser from the options and train."""
    args = parse_args()
    if args.img_size is None:
        args.img_size = 96 if args.model == "small" else 160
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = ROOT / "runs" / "cnn" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()

    # ---- data -------------------------------------------------------------
    train_roots = [crop_roots(src, "train", args.variant) for src in args.train_sources]
    train_set = CoinCropDataset(train_roots, build_transforms(args.img_size, train=True))
    val_roots = [crop_roots(src, "val", args.variant) for src in args.val_sources]
    val_set = CoinCropDataset(val_roots,
                              build_transforms(args.img_size, train=False))
    counts = train_set.class_counts()
    print(f"train: {len(train_set)} crops  "
          + "  ".join(f"{c}={n}" for c, n in zip(CLASS_NAMES, counts)))
    print(f"val  : {len(val_set)} crops ({' + '.join(args.val_sources)}, {args.variant})")

    # shuffle only the training data: the order of a batch must not carry
    # information, but validation results are easier to compare unshuffled
    # workers: augmentation (affine warp, colour jitter) runs on the CPU; with
    # workers > 0 it happens in separate processes while the network computes.
    # persistent_workers keeps them alive between epochs (on Windows every new
    # worker starts a fresh Python interpreter). pin_memory speeds up the copy
    # to a GPU and is pointless on the CPU.
    loader_opts = {"num_workers": args.workers,
                   "persistent_workers": args.workers > 0,
                   "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              **loader_opts)
    val_loader = DataLoader(val_set, batch_size=64, **loader_opts)

    # ---- loss -------------------------------------------------------------
    weights = None if args.no_class_weights else class_weights(counts).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    config["class_weights"] = None if weights is None else weights.tolist()
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    # ---- model + training -------------------------------------------------
    model = build_model(args.model).to(device)
    print(f"model: {args.model}, {count_parameters(model):,} parameters, device {device}")

    if args.model == "small":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                      weight_decay=args.weight_decay)
        history = fit(model, train_loader, val_loader, criterion, optimizer, device,
                      args.epochs, out_dir, config, patience=args.patience)
        plot_history(history, out_dir / "curves.png")
    else:
        # Phase 1: only the new head learns, the ImageNet features stay fixed
        set_backbone_trainable(model, trainable_layers=())
        print(f"phase 1: {count_parameters(model, trainable_only=True):,} trainable parameters")
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=args.lr, weight_decay=args.weight_decay)
        history = fit(model, train_loader, val_loader, criterion, optimizer, device,
                      args.freeze_epochs, out_dir, config, patience=args.freeze_epochs,
                      log_prefix="[phase 1] ")
        boundary = len(history["val_loss"])

        # Phase 2: also fine-tune the last two residual stages, with a 10x
        # smaller learning rate so the pre-trained weights are only adjusted,
        # not destroyed (lecture book p. 67-68)
        set_backbone_trainable(model, trainable_layers=("layer3", "layer4"))
        print(f"phase 2: {count_parameters(model, trainable_only=True):,} trainable parameters")
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=args.lr / 10, weight_decay=args.weight_decay)
        history = fit(model, train_loader, val_loader, criterion, optimizer, device,
                      args.epochs, out_dir, config, patience=args.patience,
                      history=history, log_prefix="[phase 2] ")
        plot_history(history, out_dir / "curves.png", phase_boundary=boundary)

    print(f"\nbest val macro-F1 {history['best_val_macro_f1']:.3f} "
          f"(acc {history['best_val_acc']:.3f}) in epoch {history['best_epoch']}")
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
