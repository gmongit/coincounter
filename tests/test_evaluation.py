"""Tests der Kennzahlen mit von Hand nachgerechneten Fällen:  python -m pytest tests"""
import pytest

from coincounter.evaluation import evaluate_photo, iou, match_coins, summarize
from coincounter.pipeline import Coin

C1, C20, C50, E1 = 0, 4, 5, 6  # Indizes in CLASS_NAMES


def coin(cx, cls=None, conf=1.0):
    return Coin(cx, 0.5, 0.1, 0.1, conf=conf, cls=cls)


def test_iou():
    assert iou(coin(0.5), coin(0.5)) == pytest.approx(1)
    assert iou(coin(0.5), coin(0.55)) == pytest.approx(1 / 3)  # halbe Breite überlappt
    assert iou(coin(0.2), coin(0.8)) == 0


def test_double_detection_counts_once():
    pairs, false_pos, missed = match_coins([coin(0.5, conf=0.6), coin(0.51, conf=0.9)], [coin(0.5)])
    assert [p.conf for p, _ in pairs] == [0.9]
    assert [p.conf for p in false_pos] == [0.6]
    assert missed == []


def test_error_types_and_totals():
    labels = [coin(0.1, C20), coin(0.3, C50), coin(0.5, E1)]
    preds = [coin(0.1, C20), coin(0.3, C20), coin(0.9, C1)]  # richtig, verwechselt, falscher Treffer; 1e fehlt
    photo = evaluate_photo("x", preds, labels)
    assert (photo["tp"], photo["fp"], photo["fn"], photo["misclassified"]) == (2, 1, 1, 1)
    assert (photo["true_cent"], photo["pred_cent"]) == (170, 41)
    r = summarize([photo, evaluate_photo("y", [coin(0.1, E1)], [coin(0.1, E1)])])
    assert r["precision"] == r["recall"] == r["f1"] == pytest.approx(3 / 4)
    assert r["class_acc"] == pytest.approx(2 / 3)
    assert r["exact_rate"] == 0.5
    assert r["mae_cent"] == pytest.approx(129 / 2)
    assert r["bias_cent"] == pytest.approx(-129 / 2)
    assert r["confusion"][C50][C20] == 1


def test_cancelling_errors_are_exact_but_not_flawless():
    photo = evaluate_photo("x", [coin(0.1, C50), coin(0.3, C20)], [coin(0.1, C20), coin(0.3, C50)])
    r = summarize([photo])
    assert r["exact_rate"] == 1 and r["flawless_rate"] == 0


def test_unclassified_has_no_amounts():
    r = summarize([evaluate_photo("x", [coin(0.1)], [coin(0.1, C20)]), evaluate_photo("y", [], [coin(0.1, C20)])])
    assert r["recall"] == 0.5
    assert r["class_acc"] is r["exact_rate"] is r["mae_cent"] is r["misclassified"] is None


def test_misclassified_is_none_without_classes():
    photo = evaluate_photo("x", [coin(0.1)], [coin(0.1, C20)])
    assert photo["tp"] == 1
    assert photo["misclassified"] is None and photo["pred_cent"] is None
    # auch wenn nur der falsche Treffer keine Klasse hat, passend zu pred_cent
    photo = evaluate_photo("x", [coin(0.1, C20), coin(0.9)], [coin(0.1, C20)])
    assert (photo["tp"], photo["fp"]) == (1, 1)
    assert photo["misclassified"] is None and photo["pred_cent"] is None


def test_photo_without_detections():
    r = summarize([evaluate_photo("x", [], [coin(0.1, E1)])])
    assert r["precision"] is None and r["recall"] == 0 and r["mae_cent"] == 100
