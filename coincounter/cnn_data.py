"""Datasets and augmentation for the coin crop classifier (CNN).

A sample is one square crop of a single coin, stored in a folder per class
(``<root>/<class>/<file>.jpg``), e.g. ``data/crops/dataset2/train/2e/017_3.jpg``
or ``datasets/coins-dataset/classified/train/2e/...``.

Project : coincounter - Digital Image Processing group assignment (WS 2026)
Author  : Simen Cherubin
Date    : 2026-12-11
AI usage: implementation and debugging assisted by Claude (Anthropic);
          design decisions, review and testing by the author.
"""
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

from coincounter.constants import CLASS_NAMES, DATA_OUT, DATASETS

# Mean / std of ImageNet (RGB). Pre-trained torchvision models expect inputs
# normalised with these values, so we use them for every model to keep the
# pipeline identical.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Fill colour for pixels that rotation / shifting moves into the image.
# The mean colour becomes ~0 after normalisation, i.e. "no information",
# whereas black would add an artificial dark border the net could learn.
FILL_RGB = [round(255 * m) for m in IMAGENET_MEAN]

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def crop_roots(source, split, variant="raw"):
    """Return the folder that holds the crops of one data source and split.

    Parameters
    ----------
    source : {"dataset2", "coins", "euro_small"}
        ``"dataset2"`` = crops cut from the Kaggle photos,
        ``"coins"`` = the ready-made crops of kaa/coins-dataset,
        ``"euro_small"`` = crops cut from the Roboflow photos
        (``scripts/prepare_euro_small_crops.py``).
    split : {"train", "val", "test"}
        Data split. dataset2 has train/val, coins-dataset has train/test,
        euro_small has train/val/test.
    variant : {"raw", "pp"}, optional
        Only for dataset2: crops from raw (``"raw"``) or preprocessed
        (``"pp"``) photos. coins-dataset only exists as raw crops.

    Returns
    -------
    pathlib.Path
        Folder with one sub folder per class.
    """
    if source == "dataset2":
        folder = "dataset2" if variant == "raw" else "dataset2_pp"
        return DATA_OUT / "crops" / folder / split
    if source == "coins":
        return DATASETS / "coins-dataset" / "classified" / split
    if source == "euro_small":
        return DATA_OUT / "crops" / "euro_small" / split
    raise ValueError(f"unknown source: {source}")


def build_transforms(img_size, train):
    """Create the preprocessing / augmentation pipeline for one crop.

    Parameters
    ----------
    img_size : int
        Side length of the square network input in pixels.
    train : bool
        If True, add random augmentation (only used for training).

    Returns
    -------
    torchvision.transforms.v2.Compose
        Callable that turns a PIL image into a normalised float tensor
        of shape ``(3, img_size, img_size)``.

    Notes
    -----
    Augmentation choices (see lecture book p. 53):

    * rotation 0-360 deg: coins lie in any orientation on the table,
    * small shift and scale: YOLO boxes are not perfectly centred,
    * brightness / contrast / saturation / small hue: changing light,
    * NO flipping: digits and text on a coin would become mirrored,
      which never happens in a real photo.
    """
    steps = [v2.ToImage(), v2.Resize((img_size, img_size), antialias=True)]
    if train:
        steps += [
            v2.RandomAffine(degrees=180, translate=(0.06, 0.06), scale=(0.9, 1.1),
                            fill=FILL_RGB),
            v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),
        ]
    steps += [
        v2.ToDtype(torch.float32, scale=True),  # uint8 [0, 255] -> float [0, 1]
        v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return v2.Compose(steps)


class CoinCropDataset(Dataset):
    """Coin crops from one or more class folders, held in memory.

    The class index always follows ``CLASS_NAMES`` (1c ... 2e), not the
    alphabetical folder order that ``torchvision.datasets.ImageFolder``
    would use ("10c" < "1c" < ...).

    Parameters
    ----------
    roots : list of pathlib.Path
        Folders that contain one sub folder per class name.
    transform : callable, optional
        Applied to every PIL image when it is requested.

    Attributes
    ----------
    paths : list of pathlib.Path
        File of every sample.
    labels : list of int
        Class index of every sample.
    """

    def __init__(self, roots, transform=None):
        self.transform = transform
        self.paths = []
        self.labels = []
        for root in roots:
            root = Path(root)
            if not root.is_dir():
                raise FileNotFoundError(f"crop folder not found: {root}")
            for idx, name in enumerate(CLASS_NAMES):
                class_dir = root / name
                if not class_dir.is_dir():
                    continue
                for path in sorted(class_dir.iterdir()):
                    if path.suffix.lower() in IMAGE_SUFFIXES:
                        self.paths.append(path)
                        self.labels.append(idx)
        if not self.paths:
            raise ValueError(f"no images found in {roots}")

        # The data set is small (< 11,000 crops), so loading everything once
        # avoids reading the same JPEG from disk in every epoch.
        self.images = [Image.open(p).convert("RGB") for p in self.paths]

    def __len__(self):
        """Return the number of samples."""
        return len(self.paths)

    def __getitem__(self, index):
        """Return ``(image_tensor, label)`` of one sample."""
        image = self.images[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[index]

    def class_counts(self):
        """Return the number of samples per class in ``CLASS_NAMES`` order.

        Returns
        -------
        list of int
            Count for every class, zero if a class is missing.
        """
        counter = Counter(self.labels)
        return [counter.get(i, 0) for i in range(len(CLASS_NAMES))]


def class_weights(counts):
    """Inverse-frequency class weights for the cross-entropy loss.

    A class with few samples gets a large weight, so every class contributes
    roughly equally to the loss (lecture book p. 27, ``class_weight``).

    Parameters
    ----------
    counts : list of int
        Number of training samples per class.

    Returns
    -------
    torch.Tensor
        Float tensor of shape ``(n_classes,)`` with mean 1. Classes without
        samples get weight 0.
    """
    counts = torch.tensor(counts, dtype=torch.float32)
    weights = torch.where(counts > 0, counts.sum() / (len(counts) * counts.clamp(min=1)),
                          torch.zeros_like(counts))
    return weights / weights[weights > 0].mean()
