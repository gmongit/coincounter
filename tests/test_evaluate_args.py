"""Tests der Kommandozeile von scripts/evaluate.py:  python -m pytest tests"""
from pathlib import Path

import pytest

from coincounter.constants import DATASETS
from scripts.evaluate import parse_args


def test_defaults_are_dataset2_val():
    args = parse_args([])
    assert args.images == DATASETS / "dataset2" / "val.txt"
    assert args.name == "val"


def test_images_without_name_is_rejected(capsys):
    with pytest.raises(SystemExit) as error:
        parse_args(["--images", "datasets/testset/images"])
    assert error.value.code == 2
    assert "muss auch --name" in capsys.readouterr().err


def test_images_with_name():
    args = parse_args(["--images", "datasets/testset/images", "--name", "testset_neu"])
    assert args.images == Path("datasets/testset/images")
    assert args.name == "testset_neu"


def test_name_without_images_still_uses_val_photos():
    args = parse_args(["--name", "pre_val_clahe"])
    assert args.images == DATASETS / "dataset2" / "val.txt"
    assert args.name == "pre_val_clahe"
