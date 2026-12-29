"""Tests der klassischen Klassifikation (Farbe + Größe) an gezeichneten Münzen:  python -m pytest tests"""
import cv2 as cv
import numpy as np
import pytest

from coincounter.constants import CLASS_DIAMETER_MM, CLASS_NAMES
from coincounter.feature_classifier import add_size, classify_coins, color_features, load_model

# (a, b) von Mitte und Randring. Innerhalb einer Gruppe absichtlich gleich: dort entscheidet nur die Größe.
COPPER, GOLD = (17, 20, 17, 20), (6, 26, 6, 26)
COLORS = {"1c": COPPER, "2c": COPPER, "5c": COPPER, "10c": GOLD, "20c": GOLD, "50c": GOLD,
          "1e": (4, 4, 6, 26), "2e": (6, 26, 4, 4)}
MODEL = {"means": np.array([COLORS[c] for c in CLASS_NAMES], float),
         "covs": np.array([9 * np.eye(4)] * len(CLASS_NAMES))}


def bgr(a, b, lightness=70):
    pixel = cv.cvtColor(np.array([[[lightness, a, b]]], np.float32), cv.COLOR_LAB2BGR)[0, 0]
    return tuple(int(round(float(v) * 255)) for v in pixel)


def draw(coins, colors, height, width):
    """Münzen (x, y, r) auf grauem Grund; Farbe pro Münze: (a, b) der Mitte und (a, b) des Rings."""
    img = np.full((height, width, 3), 60, np.uint8)
    for (x, y, r), (a, b, ring_a, ring_b) in zip(coins, colors, strict=True):
        center = round(x), round(y)
        cv.circle(img, center, round(r), bgr(ring_a, ring_b), -1)
        cv.circle(img, center, round(0.7 * r), bgr(a, b), -1)
    return img


def radius(name, px_per_mm):
    return CLASS_DIAMETER_MM[name] * px_per_mm / 2


def classify(names, coins, height, width, model=MODEL):
    """Zeichnet Münzen in den Farben von names und gibt [(Klassenname, Wahrscheinlichkeit)] zurück."""
    img = draw(coins, [COLORS[n] for n in names], height, width)
    return [(CLASS_NAMES[c], p) for c, p in classify_coins(img, coins, model)]


# --- Farbmerkmale -------------------------------------------------------------------------------

def test_color_features_separate_center_and_ring():
    coin = (100, 100, 60)
    feats = color_features(draw([coin], [COLORS["2e"]], 200, 200), [coin])
    assert feats.shape == (1, 4)
    assert feats[0] == pytest.approx(COLORS["2e"], abs=1)


def test_color_features_of_coin_cut_off_at_border():
    coins = [(0, 100, 60), (300, 200, 60)]  # links halb, unten rechts nur ein Viertel sichtbar
    feats = color_features(draw(coins, [COLORS["1e"], COLORS["2e"]], 200, 300), coins)
    assert feats[0] == pytest.approx(COLORS["1e"], abs=1)
    assert feats[1] == pytest.approx(COLORS["2e"], abs=1)


# --- Gemeinsamer Größenmaßstab ------------------------------------------------------------------

@pytest.mark.parametrize("px_per_mm", [4, 8])
def test_all_classes_at_any_common_scale(px_per_mm):
    coins = [(110 + 220 * i, 120, radius(n, px_per_mm)) for i, n in enumerate(CLASS_NAMES)]
    assert [n for n, _ in classify(CLASS_NAMES, coins, 240, 220 * len(CLASS_NAMES))] == CLASS_NAMES


@pytest.mark.parametrize("name", ["10c", "20c", "50c"])
def test_same_coin_is_decided_by_size_of_neighbour(name):
    """Die goldene Münze ist immer gleich groß gezeichnet, nur die 1€-Münze daneben gibt den Maßstab vor."""
    px_per_mm = 120 / CLASS_DIAMETER_MM[name]
    coins = [(100, 120, 60), (300, 120, radius("1e", px_per_mm))]
    (found, prob), (neighbour, _) = classify([name, "1e"], coins, 240, 480)
    assert (found, neighbour) == (name, "1e")
    assert prob > 0.9


def test_scale_may_grow_towards_bottom_of_tilted_photo():
    names, ys = ["1e", "20c", "1e"], [100, 500, 900]
    # Der Logarithmus des Maßstabs wächst über die Bildhöhe um 0.3; ohne Ausgleich passt 10c besser als 20c
    coins = [(500, y, radius(n, 6 * np.exp(0.3 * (y - 500) / 1000))) for n, y in zip(names, ys)]
    assert [n for n, _ in classify(names, coins, 1000, 1000)] == names


# --- Einzelmünze --------------------------------------------------------------------------------

@pytest.mark.parametrize("r", [40, 80])
def test_single_coin_is_decided_by_color_only(r):
    [(name, prob)] = classify(["2e"], [(100, 100, r)], 200, 200)
    assert name == "2e" and prob > 0.9
    # Bekannte Schwachstelle: innerhalb einer Farbgruppe bleibt es geraten, egal wie groß die Münze ist
    [(name, prob)] = classify(["50c"], [(100, 100, r)], 200, 200)
    assert name in ("10c", "20c", "50c")
    assert prob == pytest.approx(1 / 3, abs=0.01)


def test_add_size_leaves_single_coin_unchanged():
    loglik = np.arange(8.0)[None]
    assert np.array_equal(add_size(loglik, [120], [0.5]), loglik)


def test_no_coins():
    assert classify_coins(np.zeros((50, 50, 3), np.uint8), [], MODEL) == []


# --- Mitgeliefertes Farbmodell ------------------------------------------------------------------

@pytest.mark.parametrize("name", ["1e", "2e"])
def test_shipped_model_recognizes_bimetal_coins(name):
    """Münze in den mittleren Farben ihrer Klasse; nur 1€ und 2€ sind allein an der Farbe klar erkennbar."""
    model = load_model()
    coin = (100, 100, 60)
    img = draw([coin], [model["means"][CLASS_NAMES.index(name)]], 200, 200)
    [(found, _)] = classify_coins(img, [coin], model)
    assert CLASS_NAMES[found] == name
