"""Tests des Entscheidungsbaums gegen falsche Treffer an gezeichneten Formen:  python -m pytest tests"""
import cv2 as cv
import numpy as np
import pytest

from coincounter.coin_filter import FEATURES, coin_features, decide, filter_coins, load_tree
from coincounter.pipeline import Coin

BOX = Coin(0.5, 0.5, 0.4, 0.4)


def coin_img(size=400):
    img = np.full((size, size, 3), 60, np.uint8)
    cv.circle(img, (size // 2, size // 2), size // 5, (60, 140, 190), -1, cv.LINE_AA)
    return img


def diamond_img(size=400):
    """Raute wie beim gesteppten Leder: helle Nähte, innen und außen gleiche Farbe."""
    img = np.full((size, size, 3), 60, np.uint8)
    m, r = size // 2, size // 5
    pts = np.array([[m - r, m], [m, m - r], [m + r, m], [m, m + r]])
    cv.polylines(img, [pts], True, (110, 110, 110), 4, cv.LINE_AA)
    return img


def test_keeps_coin_and_drops_diamond():
    tree = load_tree()
    assert filter_coins(coin_img(), [BOX], tree) == [BOX]
    assert filter_coins(diamond_img(), [BOX], tree) == []


def test_features_do_not_depend_on_resolution():
    small, large = (coin_features(coin_img(s), [BOX])[0] for s in (400, 1600))
    spread = FEATURES.index("edge_spread")
    assert small[spread] == pytest.approx(large[spread], abs=0.02)


def test_coin_cut_off_at_border_and_empty_list():
    img = coin_img()[:, 200:]  # nur die rechte Hälfte sichtbar
    assert np.isfinite(coin_features(img, [Coin(0.2, 0.5, 0.4, 0.4)])).all()
    assert filter_coins(img, [], load_tree()) == []


def test_padded_pixels_do_not_count_as_surroundings():
    """Box fast ganz links außerhalb: beim Radius 1,2 sind weniger als 10 der 72 Winkel im Foto.

    Nur die erste Spalte ist rot. Innen liegen nur aufgefüllte (rote) Pixel, die sichtbare Umgebung ist grau.
    Würden die aufgefüllten Pixel zur Umgebung zählen, wäre sie auch rot und color_diff etwa 0.
    """
    size, r = 280, 70
    img = np.full((size, size, 3), 120, np.uint8)
    img[:, 0] = (0, 0, 200)
    box = Coin(-1.19 * r / size, 0.5, 2 * r / size, 2 * r / size)
    assert coin_features(img, [box])[0][FEATURES.index("color_diff")] > 50


def test_decide_returns_path():
    tree = {"feature": "aspect", "threshold": 0.5, "le": {"coin": False}, "gt": {"coin": True}}
    values = [0.0] * (len(FEATURES) - 1)
    assert decide(tree, values + [0.9]) == (True, ["aspect 0.900 > 0.5"])
    assert decide(tree, values + [0.4])[0] is False
