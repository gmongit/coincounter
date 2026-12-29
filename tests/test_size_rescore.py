"""Tests der Größenkorrektur für das CNN mit erfundenen Wahrscheinlichkeiten:  python -m pytest tests

cnn_weight steht überall fest im Test, damit eine spätere Abstimmung von CNN_WEIGHT die Tests nicht bricht.
"""
import numpy as np
import pytest

from coincounter.constants import CLASS_DIAMETER_MM, CLASS_NAMES
from coincounter.pipeline import Coin, make_cnn_classifier
from coincounter.size_rescore import rescore

PX_PER_MM = 8


def cnn_probs(**kwargs):
    """Wahrscheinlichkeiten in CLASS_NAMES-Reihenfolge, z. B. cnn_probs(c50=0.4, c20=0.6). Rest: je 0.0001."""
    names = {"c1": "1c", "c2": "2c", "c5": "5c", "c10": "10c", "c20": "20c", "c50": "50c", "e1": "1e", "e2": "2e"}
    p = np.full(len(CLASS_NAMES), 1e-4)
    for key, value in kwargs.items():
        p[CLASS_NAMES.index(names[key])] = value
    return p / p.sum()


def diameters(names, px_per_mm=PX_PER_MM):
    return [CLASS_DIAMETER_MM[n] * px_per_mm for n in names]


def best(probs):
    return [CLASS_NAMES[i] for i in np.argmax(probs, axis=1)]


# --- Korrektur ----------------------------------------------------------------------------------

@pytest.mark.parametrize("true, unsure", [
    ("50c", cnn_probs(c20=0.6, c50=0.4)),
    ("20c", cnn_probs(c50=0.6, c20=0.4)),
    ("20c", cnn_probs(c10=0.6, c20=0.4)),
    ("5c", cnn_probs(c20=0.6, c5=0.4)),
])
def test_size_corrects_unsure_coin(true, unsure):
    """1€ und 2€ sind sicher erkannt und geben den Maßstab vor; die dritte Münze passt nur zur wahren Klasse."""
    names = ["1e", "2e", true]
    probs = [cnn_probs(e1=1), cnn_probs(e2=1), unsure]
    assert best(probs) != names
    new = rescore(probs, diameters(names), [0.5] * 3, cnn_weight=1)
    assert best(new) == names
    assert new.sum(axis=1) == pytest.approx(np.ones(3))


def test_confident_cnn_is_only_overruled_with_smaller_weight():
    """Der Größenabzug ist auf 6 begrenzt; log(1 / 0.0001) = 9.2 liegt darüber, die Hälfte davon darunter."""
    sizes = diameters(["1e", "2e", "50c"])
    probs = [cnn_probs(e1=1), cnn_probs(e2=1), cnn_probs(c20=1)]
    assert best(rescore(probs, sizes, [0.5] * 3, cnn_weight=1)) == ["1e", "2e", "20c"]
    assert best(rescore(probs, sizes, [0.5] * 3, cnn_weight=0.5)) == ["1e", "2e", "50c"]


def test_tilted_photo():
    """Der Maßstab wächst nach unten im Bild (log um 0.3 über die Bildhöhe)."""
    names, y = ["1e", "20c", "1e"], np.array([0.1, 0.5, 0.9])
    sizes = np.array(diameters(names)) * np.exp(0.3 * (y - 0.5))
    probs = [cnn_probs(e1=1), cnn_probs(c10=0.6, c20=0.4), cnn_probs(e1=1)]
    assert best(rescore(probs, sizes, y, cnn_weight=1)) == names


# --- Sonderfälle --------------------------------------------------------------------------------

def test_single_coin_and_empty_list_stay_unchanged():
    probs = [cnn_probs(c20=0.6, c50=0.4)]
    assert np.array_equal(rescore(probs, [100], [0.5], cnn_weight=0.5), probs)
    assert len(rescore([], [], [])) == 0


def test_zero_probabilities_stay_finite():
    names = ["1e", "50c"]
    probs = np.eye(len(CLASS_NAMES))[[CLASS_NAMES.index(n) for n in names]]
    new = rescore(probs, diameters(names), [0.5, 0.5], cnn_weight=1)
    assert np.isfinite(new).all()
    assert best(new) == names


# --- Einbau in die Pipeline ---------------------------------------------------------------------

@pytest.mark.parametrize("use_size, expected", [(False, "20c"), (True, "50c")])
def test_pipeline_switch(monkeypatch, tmp_path, use_size, expected):
    """Ohne Schalter bleibt die CNN-Klasse stehen. Querformat: Box-Breite und -Höhe sind verschieden normiert."""
    from coincounter import cnn_inference, cnn_models, size_rescore

    probs = [cnn_probs(e1=1), cnn_probs(e2=1), cnn_probs(c20=0.6, c50=0.4)]
    results = [{"class": CLASS_NAMES[p.argmax()], "prob": float(p.max()), "probs": p.tolist()} for p in probs]
    monkeypatch.setattr(cnn_models, "load_checkpoint", lambda path: (None, {}))
    monkeypatch.setattr(cnn_inference, "classify_boxes", lambda *args: results)
    # Der Standardwert von cnn_weight wird beim Import festgelegt, deshalb die Funktion ersetzen
    monkeypatch.setattr(size_rescore, "rescore", lambda p, d, y: rescore(p, d, y, cnn_weight=1))
    weights = tmp_path / "best.pt"
    weights.touch()

    H, W = 500, 1000
    coins = [Coin(0.2 + 0.3 * i, 0.5, d / W, d / H) for i, d in enumerate(diameters(["1e", "2e", "50c"]))]
    classify = make_cnn_classifier(weights, use_size=use_size)
    coins = classify(np.zeros((H, W, 3), np.uint8), coins)
    assert [c.name for c in coins] == ["1e", "2e", expected]


def test_classify_boxes_returns_all_probabilities():
    from coincounter.cnn_inference import classify_boxes
    from coincounter.cnn_models import SmallCNN

    [res] = classify_boxes(SmallCNN(), {"img_size": 32}, np.zeros((100, 100, 3), np.uint8), [(0.5, 0.5, 0.4, 0.4)])
    assert len(res["probs"]) == len(CLASS_NAMES)
    assert sum(res["probs"]) == pytest.approx(1, abs=1e-5)
    assert CLASS_NAMES[int(np.argmax(res["probs"]))] == res["class"]
    assert max(res["probs"]) == res["prob"]


def test_evaluate_accepts_cnn_size():
    from scripts.evaluate import parse_system
    assert parse_system("yolo_tree+cnn_size") == ("yolo_tree", "cnn_size")
