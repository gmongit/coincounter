"""Unit tests for the CNN data pipeline, models and training loop.

Run from the project root with::

    python -m pytest tests -q

The tests use small synthetic images, so they need neither the real data
sets nor internet access (ResNet-18 is built without pre-trained weights).

Project : coincounter - Digital Image Processing group assignment (WS 2026)
Author  : Simen Cherubin
Date    : 2026-12-11
AI usage: implementation and debugging assisted by Claude (Anthropic);
          design decisions, review and testing by the author.
"""
import pickle
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import v2

from coincounter.cnn_data import CoinCropDataset, build_transforms, class_weights
from coincounter.cnn_models import (SmallCNN, build_resnet18, load_checkpoint,
                                    set_backbone_trainable)
from coincounter.cnn_train import compute_metrics, run_epoch
from coincounter.constants import CLASS_NAMES
from coincounter.crops import square_crop


@pytest.fixture
def crop_folder(tmp_path):
    """Create a tiny class-folder data set with 2 images each for 10c and 1c."""
    for name in ("10c", "1c"):
        (tmp_path / name).mkdir()
        for i in range(2):
            pixels = np.full((40, 40, 3), 50 * i, dtype=np.uint8)
            Image.fromarray(pixels).save(tmp_path / name / f"img_{i}.jpg")
    return tmp_path


def test_labels_follow_class_names_not_alphabet(crop_folder):
    """'10c' sorts before '1c' alphabetically but must get index 3."""
    dataset = CoinCropDataset([crop_folder])
    assert sorted(set(dataset.labels)) == [CLASS_NAMES.index("1c"), CLASS_NAMES.index("10c")]
    for path, label in zip(dataset.paths, dataset.labels):
        assert CLASS_NAMES[label] == path.parent.name


def test_class_counts(crop_folder):
    """Missing classes are counted as zero, in CLASS_NAMES order."""
    counts = CoinCropDataset([crop_folder]).class_counts()
    assert counts == [2, 0, 0, 2, 0, 0, 0, 0]


@pytest.mark.parametrize("train", [True, False])
def test_transform_output(crop_folder, train):
    """Every crop becomes a normalised float tensor of the requested size."""
    dataset = CoinCropDataset([crop_folder], build_transforms(64, train=train))
    image, label = dataset[0]
    assert image.shape == (3, 64, 64)
    assert image.dtype == torch.float32
    assert isinstance(label, int)


def test_no_flip_augmentation():
    """Coins must never be mirrored (text and digits would be reversed)."""
    steps = build_transforms(64, train=True).transforms
    assert not any(isinstance(s, (v2.RandomHorizontalFlip, v2.RandomVerticalFlip)) for s in steps)


def test_eval_transform_is_deterministic(crop_folder):
    """Validation input must not change between calls (no augmentation)."""
    dataset = CoinCropDataset([crop_folder], build_transforms(64, train=False))
    assert torch.equal(dataset[1][0], dataset[1][0])


def test_class_weights():
    """Rare classes get larger weights, absent classes zero, mean of the rest is 1."""
    weights = class_weights([100, 10, 0, 50, 50, 50, 50, 50])
    assert weights[1] > weights[0]
    assert weights[2] == 0
    assert torch.isclose(weights[weights > 0].mean(), torch.tensor(1.0))


@pytest.mark.parametrize("size", [64, 96])
def test_small_cnn_output_shape(size):
    """SmallCNN returns one logit per class for any input size >= 16 px."""
    model = SmallCNN().eval()
    assert model(torch.randn(2, 3, size, size)).shape == (2, len(CLASS_NAMES))


def test_resnet18_head_and_freezing():
    """The new head has 8 outputs; freezing leaves only selected stages trainable."""
    model = build_resnet18(pretrained=False).eval()
    assert model(torch.randn(1, 3, 64, 64)).shape == (1, len(CLASS_NAMES))

    set_backbone_trainable(model, trainable_layers=())
    trainable = {n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"fc"}

    set_backbone_trainable(model, trainable_layers=("layer4",))
    trainable = {n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"fc", "layer4"}


def test_metrics():
    """Macro-F1 punishes ignoring a class even when accuracy is high."""
    y_true = [0] * 9 + [1]
    y_pred = [0] * 10
    metrics = compute_metrics(y_true, y_pred)
    assert metrics["acc"] == pytest.approx(0.9)
    assert metrics["macro_f1"] < 0.2  # 8 classes, only class 0 has F1 > 0


def test_training_can_overfit_tiny_batch():
    """Sanity check of model + loop: 16 images must be learnt by heart.

    If a network cannot even memorise 16 samples, the training code has a
    bug (wrong labels, missing optimizer step, ...).
    """
    torch.manual_seed(0)
    images = torch.randn(16, 3, 32, 32)
    labels = torch.arange(16) % len(CLASS_NAMES)
    loader = DataLoader(TensorDataset(images, labels), batch_size=16)
    model = SmallCNN(dropout=0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    device = torch.device("cpu")

    first = run_epoch(model, loader, criterion, device, optimizer)
    for _ in range(60):
        last = run_epoch(model, loader, criterion, device, optimizer)
    assert last["loss"] < 0.2 * first["loss"]
    assert run_epoch(model, loader, criterion, device)["acc"] == 1.0


def test_load_checkpoint_roundtrip(tmp_path):
    """A checkpoint as written by ``fit`` loads and gives the same outputs."""
    model = SmallCNN().eval()
    config = {"model": "small", "train_sources": ["dataset2"], "variant": "raw", "img_size": 32,
              "lr": 1e-3, "no_class_weights": False, "class_weights": [1.0] * len(CLASS_NAMES)}
    torch.save({"state_dict": model.state_dict(), "config": config}, tmp_path / "best.pt")

    loaded, loaded_config = load_checkpoint(tmp_path / "best.pt")
    assert loaded_config == config
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(loaded(x), model(x))


def test_load_checkpoint_rejects_arbitrary_objects(tmp_path):
    """weights_only=True: anything but tensors and plain types is refused."""
    checkpoint = {"state_dict": SmallCNN().state_dict(),
                  "config": {"model": "small", "out_dir": Path("runs")}}
    torch.save(checkpoint, tmp_path / "best.pt")
    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(tmp_path / "best.pt")


def test_square_crop_inside_image():
    """The longer box side plus margin sets the side length: 40 px * 1.1 = 44 px."""
    img = np.random.default_rng(0).integers(0, 256, (100, 100, 3), dtype=np.uint8)
    crop = square_crop(img, 0.5, 0.5, 0.4, 0.2, margin=0.1)
    assert np.array_equal(crop, img[28:72, 28:72])


def test_square_crop_reflects_at_border():
    """A crop reaching 6 px over the left edge stays square, filled by reflection."""
    img = np.random.default_rng(0).integers(0, 256, (100, 100, 3), dtype=np.uint8)
    crop = square_crop(img, 0.05, 0.5, 0.1, 0.2, margin=0.1)
    assert crop.shape == (22, 22, 3)
    assert np.array_equal(crop[:, 6:], img[39:61, 0:16])
    assert np.array_equal(crop[:, :6], img[39:61, 0:6][:, ::-1])


def test_prepare_cnn_crops_without_white_balance(tmp_path, monkeypatch):
    """The "pp" crops are cut from photos preprocessed with wb=False."""
    from scripts import prepare_cnn_crops

    dataset = tmp_path / "dataset2"
    (dataset / "images").mkdir(parents=True)
    (dataset / "labels").mkdir()
    for split in ("train", "val"):
        cv2.imwrite(str(dataset / "images" / f"{split}.png"), np.zeros((50, 50, 3), dtype=np.uint8))
        (dataset / "labels" / f"{split}.txt").write_text("0 0.5 0.5 0.4 0.4\n")
        (dataset / f"{split}.txt").write_text(f"./images/{split}.png\n")
    seen = []

    def spy_preprocess(img, wb=True):
        seen.append(wb)
        return img

    # DATA_OUT must point to tmp_path: main() deletes the old crop folder
    monkeypatch.setattr(prepare_cnn_crops, "DS", dataset)
    monkeypatch.setattr(prepare_cnn_crops, "DATA_OUT", tmp_path / "data")
    monkeypatch.setattr(prepare_cnn_crops, "preprocess", spy_preprocess)
    monkeypatch.setattr("sys.argv", ["prepare_cnn_crops"])
    prepare_cnn_crops.main()

    assert seen == [False, False]
    out_root = tmp_path / "data" / "crops" / "dataset2_pp"
    assert (out_root / "train" / "1c" / "train_0.jpg").exists()
    assert (out_root / "val" / "1c" / "val_0.jpg").exists()


def test_read_box_file_with_and_without_conf(tmp_path):
    """YOLO prediction lines have a 6th column (conf), label files do not."""
    from coincounter.cnn_inference import read_box_file
    path = tmp_path / "boxes.txt"
    path.write_text("7 0.5 0.4 0.1 0.2 0.93\n3 0.2 0.3 0.1 0.1\n\n")
    assert read_box_file(path) == [(0.5, 0.4, 0.1, 0.2, 0.93), (0.2, 0.3, 0.1, 0.1, 1.0)]


def test_classify_boxes_swaps_bgr_to_rgb(monkeypatch):
    """The crop handed to the CNN must be RGB although OpenCV images are BGR."""
    from coincounter import cnn_inference

    image_bgr = np.zeros((100, 100, 3), dtype=np.uint8)
    image_bgr[..., 0] = 255  # pure blue in BGR order
    seen = {}

    def spy_transform(img):
        seen["pixel"] = img.getpixel((10, 10))
        return torch.zeros(3, 32, 32)

    monkeypatch.setattr(cnn_inference, "build_transforms", lambda size, train: spy_transform)
    model = SmallCNN()
    results = cnn_inference.classify_boxes(model, {"img_size": 32}, image_bgr,
                                           [(0.5, 0.5, 0.4, 0.4, 0.9)])
    assert seen["pixel"] == (0, 0, 255)  # blue ends up in the B channel of RGB
    assert len(results) == 1 and results[0]["class"] in CLASS_NAMES


def test_euro_small_class_map_uses_names_not_ids():
    """Roboflow sorts classes alphabetically; IDs must be remapped by name."""
    from scripts.prepare_euro_small_crops import class_map
    names = ['EUR-1-cent', 'EUR-1-euro', 'EUR-10-cent', 'EUR-2-cent',
             'EUR-2-euro', 'EUR-20-cent', 'EUR-5-cent', 'EUR-50-cent']
    mapping = class_map(names)
    assert mapping == {0: "1c", 1: "1e", 2: "10c", 3: "2c",
                       4: "2e", 5: "20c", 6: "5c", 7: "50c"}
    with pytest.raises(SystemExit):
        class_map(names[:-1])  # one class missing
