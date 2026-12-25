"""Tests der klassischen Münz-Detektion an gezeichneten Münzen:  python -m pytest tests"""
import cv2 as cv
import numpy as np
import pytest

from coincounter.classic_detect import (detect_coins, edge_support, fit_circle, select_circles, to_gray,
                                        to_yolo_lines)

COINS = [(200, 200, 80), (480, 250, 100), (760, 480, 60)]  # (x, y, r), nach x sortiert
METHODS = ["alt", "hough_arcs"]


def draw(coins, factor=1):
    """Einfarbige Münzen auf grauem Grund, 960x720 (= Arbeitsgröße) mal factor."""
    img = np.full((720 * factor, 960 * factor, 3), 60, np.uint8)
    for x, y, r in coins:
        cv.circle(img, (x * factor, y * factor), r * factor, (60, 140, 190), -1, cv.LINE_AA)
    return img


def assert_same_circles(found, expected, tol):
    assert len(found) == len(expected)
    for f, e in zip(sorted(found), expected):
        assert f == pytest.approx(e, abs=tol)


# --- Kreisfund ----------------------------------------------------------------------------------

@pytest.mark.parametrize("method", METHODS)
def test_finds_every_coin_once(method):
    assert_same_circles(detect_coins(draw(COINS), method=method), COINS, tol=4)


def test_circles_are_in_pixels_of_the_original_image():
    expected = [(2 * x, 2 * y, 2 * r) for x, y, r in COINS]
    assert_same_circles(detect_coins(draw(COINS, factor=2)), expected, tol=8)


@pytest.mark.parametrize("method", METHODS)
def test_empty_image_has_no_coins(method):
    assert detect_coins(draw([]), method=method) == []


def test_unknown_method():
    with pytest.raises(ValueError):
        detect_coins(draw([]), method="gibtsnicht", min_conf=0.5)


def test_fit_circle_from_quarter_arc():
    t = np.linspace(0, np.pi / 2, 50)
    x, y, r, error = fit_circle(np.column_stack([100 + 40 * np.cos(t), 70 + 40 * np.sin(t)]))
    assert (x, y, r) == pytest.approx((100, 70, 40))
    assert error == pytest.approx(0, abs=1e-6)


def test_edge_support_is_high_only_on_the_coin_edge():
    x, y, r = COINS[0]
    on_edge, shifted, background = edge_support(to_gray(draw(COINS)), [(x, y, r), (x + 30, y, r), (200, 550, r)])
    assert on_edge > 0.9
    assert shifted < 0.3  # schneidet den Münzrand nur an zwei Stellen
    assert background == 0


# --- Randmünze ----------------------------------------------------------------------------------

@pytest.mark.parametrize("method", METHODS)
def test_finds_coin_cut_off_at_border(method):
    coin = (64, 360, 80)  # links fehlen 16 px, rund 80 % des Umfangs sind sichtbar
    assert_same_circles(detect_coins(draw([coin]), method=method), [coin], tol=4)


def test_edge_support_counts_invisible_part_as_missing():
    coin = (40, 360, 80)  # sichtbar ist cos(t) >= -0.5, also 240 von 360 Grad
    assert edge_support(to_gray(draw([coin])), [coin])[0] == pytest.approx(2 / 3, abs=0.06)


# --- Überlappungen und Ausgabeformat ------------------------------------------------------------

def test_select_keeps_outer_edge_and_touching_neighbour():
    outer, inner, neighbour, weak = (100, 100, 90), (100, 100, 63), (280, 100, 90), (600, 100, 90)
    found = select_circles([inner, outer, neighbour, weak], [1.0, 0.9, 0.8, 0.2], min_conf=0.3)
    assert found == [(*outer, 0.9), (*neighbour, 0.8)]


def test_yolo_line():
    assert to_yolo_lines([(100, 50, 20, 0.9)], 200, 100) == ["0 0.500000 0.500000 0.200000 0.400000 0.9000"]
