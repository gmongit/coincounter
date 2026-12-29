"""Tests der Aufschlüsselung mit von Hand nachgerechneten Fällen:  python -m pytest tests/test_breakdown.py"""
import sys

import pytest

from coincounter.constants import ROOT
from scripts import breakdown
from scripts.breakdown import (CONDITIONS, add_conditions, describe, group_by, false_positive_table, make_report,
                               merge_runs, read_run, read_table, wilson)

RUN_HEADER = "system,name,tp,fp,fn,misclassified,true_cent,pred_cent\n"
TABLE_HEADER = "image,original,untergrund,blitz,winkel,seite,fremdmuenzen,betrag_cent,notiz\n"

# Fehler von B: 0, +10, -30, +100 ct
RUN_B = RUN_HEADER + ("B,a.jpg,1,0,0,0,100,100\n"
                      "B,b.jpg,3,0,0,1,80,90\n"
                      "B,c.jpg,2,1,2,0,200,170\n"
                      "B,d.jpg,4,2,0,1,300,400\n")
TABLE = TABLE_HEADER + ("a.jpg,,hell,nein,oben,zahl,nein,,\n"
                        "b.jpg,,hell,ja,oben,kopf,nein,,\n"
                        "c.jpg,,leder,nein,schraeg,kopf,nein,,\n"
                        "d.jpg,,leder,nein,oben,gemischt,ja,,\n")


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def load(tmp_path, run=RUN_B, table=TABLE):
    systems = merge_runs([write(tmp_path / "run.csv", run)])
    add_conditions(systems, read_table(write(tmp_path / "table.csv", table), ["image", *CONDITIONS]))
    return systems


@pytest.mark.parametrize("k, n, low, high", [(24, 67, 0.2540, 0.4778), (9, 67, 0.0723, 0.2360), (6, 67, 0.0417, 0.1819)])
def test_wilson_matches_hand_calculation(k, n, low, high):
    assert wilson(k, n) == pytest.approx((low, high), abs=2e-4)


def test_wilson_at_the_limits():
    # k = 0: Obergrenze z² / (n + z²); k = n ist gespiegelt
    limit = 1.96**2 / (10 + 1.96**2)
    assert wilson(0, 10) == pytest.approx((0, limit))
    assert wilson(10, 10) == pytest.approx((1 - limit, 1))


def test_describe(tmp_path):
    r = describe(load(tmp_path)["B"])
    assert (r["photos"], r["coins"], r["fp"], r["fn"]) == (4, 12, 3, 2)
    assert r["recall"] == pytest.approx(10 / 12)
    assert r["class_acc"] == pytest.approx(8 / 10)
    assert (r["exact"], r["exact_rate"]) == (1, 0.25)
    assert r["mae_cent"] == 35 and r["bias_cent"] == 20
    assert r["median_cent"] == 20  # Mittel aus 10 und 30
    assert r["worst_cent"] == 100


def test_worst_error_keeps_its_sign(tmp_path):
    photos = load(tmp_path)["B"]
    assert describe([p for p in photos if p["name"] != "d.jpg"])["worst_cent"] == -30


def test_groups(tmp_path):
    photos = load(tmp_path)["B"]
    names = {value: [p["name"] for p in group] for value, group in group_by(photos, "untergrund").items()}
    assert names == {"hell": ["a.jpg", "b.jpg"], "leder": ["c.jpg", "d.jpg"]}
    # c.jpg: 2 gefunden + 2 übersehen, zählt nicht als Einzelmünze
    assert [p["name"] for p in group_by(photos, "einzeln")["ja"]] == ["a.jpg"]


def test_empty_condition_stays_visible(tmp_path):
    photos = load(tmp_path, table=TABLE.replace("a.jpg,,hell", "a.jpg,,"))["B"]
    assert len(group_by(photos, "untergrund")["(leer)"]) == 1


def test_false_positives_by_background_and_foreign_coins(tmp_path):
    lines = false_positive_table(load(tmp_path))
    assert lines[-2].split() == ["System", "hell", "leder", "gesamt"]
    assert lines[-1].split() == "B 0 / 0 1 / 2 1 / 2".split()


def test_detector_without_classes(tmp_path):
    # b.jpg ohne Treffer: evaluate schreibt dort 0 statt leer
    run = RUN_HEADER + ("yolo,a.jpg,1,0,0,0,100,\nyolo,b.jpg,0,0,3,0,80,0\n"
                        "yolo,c.jpg,4,0,0,0,200,\nyolo,d.jpg,4,0,0,0,300,\n")
    systems = load(tmp_path, run=run)
    r = describe(group_by(systems["yolo"], "blitz")["ja"])
    assert r["recall"] == 0
    assert r["exact"] is r["exact_ci"] is r["median_cent"] is r["class_acc"] is None
    make_report(systems)  # leere Werte müssen sich ausgeben lassen


def test_missing_photo_stops(tmp_path):
    with pytest.raises(SystemExit, match="d.jpg"):
        load(tmp_path, table=TABLE.replace("d.jpg,,leder,nein,oben,gemischt,ja,,\n", ""))
    with pytest.raises(SystemExit, match="d.jpg"):
        load(tmp_path, run=RUN_B.replace("B,d.jpg,4,2,0,1,300,400\n", ""))


def test_duplicate_photo_stops(tmp_path):
    with pytest.raises(SystemExit, match="mehrfach"):
        load(tmp_path, run=RUN_B + "B,a.jpg,1,0,0,0,100,100\n")
    with pytest.raises(SystemExit, match="mehrfach"):
        load(tmp_path, table=TABLE + "a.jpg,,hell,nein,oben,zahl,nein,,\n")


def test_different_labels_stop(tmp_path):
    run = RUN_B + RUN_B.removeprefix(RUN_HEADER).replace("B,", "B2,").replace("100,100", "50,100")
    with pytest.raises(SystemExit, match="a.jpg hat andere Labels"):
        load(tmp_path, run=run)


def test_same_system_in_two_runs_stops(tmp_path):
    path = write(tmp_path / "run.csv", RUN_B)
    with pytest.raises(SystemExit, match="mehreren"):
        merge_runs([path, path])


def test_missing_file_and_column_stop(tmp_path):
    with pytest.raises(SystemExit, match="Datei fehlt"):
        read_run(tmp_path / "fehlt.csv")
    with pytest.raises(SystemExit, match="pred_cent"):
        read_run(write(tmp_path / "run.csv", "system,name,tp,fp,fn,misclassified,true_cent\n"))


def test_main_merges_runs_and_writes_file(tmp_path, monkeypatch):
    runs = tmp_path / "runs" / "eval"
    for name, text in {"eins": RUN_B, "zwei": RUN_B.replace("B,", "B2,")}.items():
        (runs / name).mkdir(parents=True)
        write(runs / name / "photos.csv", text)
    table = write(tmp_path / "table.csv", TABLE)
    monkeypatch.setattr(breakdown, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["breakdown", "eins", "zwei", "--conditions", str(table)])
    breakdown.main()
    rows = [line.split() for line in (runs / "eins" / "breakdown.txt").read_text(encoding="utf-8").splitlines()]
    assert ["B", "4", "3", "2"] in [row[:4] for row in rows]
    assert ["B2", "4", "3", "2"] in [row[:4] for row in rows]
    assert ["leder", "B2", "2", "3", "2"] in [row[:5] for row in rows]


# Werte aus dem Bericht (Tabellen tab:test und tab:tree, Mediane im Text). Ein neuer Lauf gehört in einen eigenen Ordner.
@pytest.mark.parametrize("run, system, exact, ci, median_cent", [
    ("testset_final", "A", 9, (7, 24), 25),
    ("testset_final", "B", 24, (25, 48), 26),
    ("testset_final", "C", 6, (4, 18), 37),
    ("testset_final", "classic+cnn", 23, (24, 46), 20),
    ("tree_test_B2", "B2", 26, (28, 51), 9),
    ("testset_berichtigt", "A", 9, (8, 25), 24),
    ("testset_berichtigt", "B", 24, (27, 50), 19.5),
    ("testset_berichtigt", "C", 6, (4, 19), 34.5),
    ("testset_berichtigt", "classic+cnn", 23, (25, 48), 15.5),
    ("testset_berichtigt", "B2", 26, (29, 53), 9),
])
def test_reproduces_report(run, system, exact, ci, median_cent):
    path = ROOT / "runs" / "eval" / run / "photos.csv"
    if not path.exists():
        pytest.skip("runs/ liegt nicht im Repo")
    r = describe(read_run(path)[system])
    assert (r["photos"], r["exact"], r["median_cent"]) == (64 if run == "testset_berichtigt" else 67, exact, median_cent)
    assert tuple(round(100 * x) for x in r["exact_ci"]) == ci
