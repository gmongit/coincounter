"""Schlüsselt gespeicherte Testergebnisse nach Aufnahmebedingungen auf, ohne die Systeme neu laufen zu lassen.

Verbindet photos.csv eines Laufs (von scripts.evaluate) mit photos.csv des Testsets über den Bildnamen und gibt aus:
    - Kennzahlen pro System mit Wilson-Intervall der exakten Rate und Median des absoluten Fehlers
    - dieselben Kennzahlen pro Untergrund, Blitz, Winkel, Seite, Fremdmünzen und für Fotos mit einer Münze
    - falsche Treffer nach Untergrund, getrennt nach Fotos ohne und mit Fremdmünzen

Aufruf (aus dem Projekt-Root):
    python -m scripts.breakdown                 # testset_berichtigt, der Lauf des korrigierten Berichts
    python -m scripts.breakdown testset_neu     # anderer Lauf unter runs/eval/

Mehrere Läufe werden zusammengelegt, wenn sie verschiedene Systeme auf denselben Labels enthalten. Bricht ab, wenn
Lauf und Testset-Tabelle nicht dieselben Fotos enthalten. Schreibt nach runs/eval/<erster Lauf>/breakdown.txt.
"""
import argparse
import csv
from math import sqrt
from pathlib import Path
from statistics import median

from coincounter.constants import DATASETS, ROOT
from coincounter.evaluation import summarize
from scripts.evaluate import PHOTO_FIELDS, fmt

CONDITIONS = ["untergrund", "blitz", "winkel", "seite", "fremdmuenzen"]  # Spalten in photos.csv des Testsets
GROUPINGS = [*CONDITIONS, "einzeln"]  # einzeln = genau eine gelabelte Münze im Foto
Z95 = 1.96  # wie im Bericht


def wilson(k, n, z=Z95):
    """Wilson-Intervall (unten, oben) für k Erfolge bei n Versuchen."""
    p = k / n
    center = p + z**2 / (2 * n)
    half = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    scale = 1 + z**2 / n
    return max(0.0, (center - half) / scale), min(1.0, (center + half) / scale)


# --- Einlesen -----------------------------------------------------------------------------------

def read_table(path, columns):
    """CSV -> Liste von dicts. Bricht ab, wenn Datei oder Spalten fehlen."""
    if not path.exists():
        raise SystemExit(f"Datei fehlt: {path}")
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in columns if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"Spalten fehlen in {path}: {', '.join(missing)}")
        return list(reader)


def read_run(path):
    """photos.csv eines Laufs -> {System: Fotos}, Fotos im Format von evaluate_photo (ohne Klassenpaare)."""
    systems = {}
    for row in read_table(path, ["system", *PHOTO_FIELDS]):
        photo = {k: int(row[k]) if row[k] else None for k in PHOTO_FIELDS if k != "name"}
        # Klassenpaare stehen nicht in der CSV, die Verwechslungsmatrix aus summarize() ist hier also nicht nutzbar
        systems.setdefault(row["system"], []).append({"name": row["name"], **photo, "class_pairs": []})
    for photos in systems.values():
        # Reiner Detektor: Fotos ohne Treffer haben Betrag 0 statt leer und sähen allein wie klassifiziert aus
        if any(p["pred_cent"] is None for p in photos):
            for p in photos:
                p["pred_cent"] = None
    return systems


def merge_runs(paths):
    """Mehrere Läufe -> {System: Fotos}. Jedes System darf nur in einem Lauf vorkommen."""
    systems = {}
    for path in paths:
        for name, photos in read_run(path).items():
            if name in systems:
                raise SystemExit(f"System {name} kommt in mehreren Läufen vor, zuletzt in {path}")
            systems[name] = photos
    if not systems:
        raise SystemExit("Keine Ergebnisse in den angegebenen Läufen.")
    return systems


def add_conditions(systems, table):
    """Trägt die Bedingungen in alle Fotos ein. Bricht ab, wenn Fotos oder Labels nicht zusammenpassen."""
    conditions = {row["image"]: {c: row[c] or "(leer)" for c in CONDITIONS} for row in table}
    if len(conditions) != len(table):
        raise SystemExit("Bildname kommt in der Testset-Tabelle mehrfach vor.")
    labels = {}
    for system, photos in systems.items():
        names = [p["name"] for p in photos]
        if len(set(names)) != len(names):
            raise SystemExit(f"{system}: Bildname kommt im Lauf mehrfach vor.")
        difference = sorted(set(names) ^ set(conditions))
        if difference:
            raise SystemExit(f"{system}: Fotos nur im Lauf oder nur in der Testset-Tabelle: {', '.join(difference)}")
        for p in photos:
            coins = p["tp"] + p["fn"]
            if labels.setdefault(p["name"], (coins, p["true_cent"])) != (coins, p["true_cent"]):
                raise SystemExit(f"{system}: {p['name']} hat andere Labels als bei den Systemen davor.")
            p.update(conditions[p["name"]], einzeln="ja" if coins == 1 else "nein")


# --- Kennzahlen ---------------------------------------------------------------------------------

def describe(photos):
    """summarize() plus Anzahl exakter Fotos, Wilson-Intervall, Median und größter Fehler."""
    result = summarize(photos)
    result.update(exact=None, exact_ci=None, median_cent=None, worst_cent=None)
    if result["mae_cent"] is not None:
        errors = [p["pred_cent"] - p["true_cent"] for p in photos]
        exact = errors.count(0)
        result.update(exact=exact, exact_ci=wilson(exact, len(photos)),
                      median_cent=median(abs(e) for e in errors), worst_cent=max(errors, key=abs))
    return result


def group_by(photos, column):
    """{Wert: Fotos}, nach Wert sortiert."""
    groups = {}
    for p in photos:
        groups.setdefault(p[column], []).append(p)
    return dict(sorted(groups.items()))


# --- Ausgabe ------------------------------------------------------------------------------------

def header(title):
    line = (f"{title:14s}{'System':14s}{'Fotos':>6s}{'FP':>5s}{'FN':>5s}{'Prec':>7s}{'Rec':>7s}{'Klasse':>8s}"
            f"{'exakt':>8s}{'Anteil':>8s}{'95-%-KI':>12s}{'MAE':>8s}{'Median':>8s}{'Bias':>8s}{'max':>7s}")
    return [line, "-" * len(line)]


def table_row(group, system, r):
    exact = "-" if r["exact"] is None else f"{r['exact']}/{r['photos']}"
    ci = "-" if r["exact_ci"] is None else "{:.0%} - {:.0%}".format(*r["exact_ci"])
    return (f"{group:14s}{system:14s}{r['photos']:6d}{r['fp']:5d}{r['fn']:5d}"
            f"{fmt(r['precision'], '.3f'):>7s}{fmt(r['recall'], '.3f'):>7s}{fmt(r['class_acc'], '.1%'):>8s}"
            f"{exact:>8s}{fmt(r['exact_rate'], '.1%'):>8s}{ci:>12s}{fmt(r['mae_cent'], '.1f'):>8s}"
            f"{fmt(r['median_cent'], '.1f'):>8s}{fmt(r['bias_cent'], '+.1f'):>8s}{fmt(r['worst_cent'], '+d'):>7s}")


def false_positive_table(systems):
    """Falsche Treffer pro Untergrund: auf Fotos ohne / mit Fremdmünzen."""
    lines = ["Falsche Treffer nach Untergrund: auf Fotos ohne / mit Fremdmünzen",
             "(Ohne Fremdmünzen sind es Treffer auf dem Hintergrund oder Doppeltreffer. Mit Fremdmünzen sind es",
             "vermutlich die Fremdmünzen selbst; aus photos.csv allein lässt sich das nicht prüfen.)"]
    grounds = list(group_by(next(iter(systems.values())), "untergrund"))
    lines.append(f"{'System':14s}" + "".join(f"{g:>12s}" for g in [*grounds, "gesamt"]))
    for system, photos in systems.items():
        cells = []
        for ground in [*grounds, None]:
            chosen = [p for p in photos if ground is None or p["untergrund"] == ground]
            foreign = sum(p["fp"] for p in chosen if p["fremdmuenzen"] == "ja")
            cells.append(f"{sum(p['fp'] for p in chosen) - foreign} / {foreign}")
        lines.append(f"{system:14s}" + "".join(f"{c:>12s}" for c in cells))
    return lines


def make_report(systems):
    """Alle Tabellen als Text."""
    first = next(iter(systems.values()))
    lines = [f"{len(first)} Fotos, {sum(p['tp'] + p['fn'] for p in first)} Münzen",
             "FP = falsche Treffer, FN = übersehen, Klasse = Anteil richtig unter den gefundenen Münzen,",
             "exakt = Fotos mit richtigem Betrag, KI = Wilson-Intervall; MAE, Median (des absoluten Fehlers), Bias und",
             "max (größter Einzelfehler) in Cent pro Foto", "", *header("alle Fotos")]
    lines += [table_row("", system, describe(photos)) for system, photos in systems.items()]
    for column in GROUPINGS:
        lines += ["", *header(column)]
        groups = {system: group_by(photos, column) for system, photos in systems.items()}
        for value in group_by(first, column):
            lines += [table_row(value, system, describe(groups[system][value])) for system in systems]
    return "\n".join([*lines, "", *false_positive_table(systems)]) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Testergebnisse nach Aufnahmebedingungen aufschlüsseln")
    ap.add_argument("runs", nargs="*", default=["testset_berichtigt"], help="Ordner unter runs/eval/")
    ap.add_argument("--conditions", type=Path, default=DATASETS / "testset" / "photos.csv",
                    help="Tabelle mit den Aufnahmebedingungen")
    ap.add_argument("--out", type=Path, help="Standard: runs/eval/<erster Lauf>/breakdown.txt")
    args = ap.parse_args()

    run_dirs = [ROOT / "runs" / "eval" / run for run in args.runs]
    systems = merge_runs([run_dir / "photos.csv" for run_dir in run_dirs])
    add_conditions(systems, read_table(args.conditions, ["image", *CONDITIONS]))

    text = f"Läufe: {', '.join(args.runs)}\nBedingungen: {args.conditions}\n" + make_report(systems)
    print(text)
    out = args.out or run_dirs[0] / "breakdown.txt"
    out.write_text(text, encoding="utf-8")
    print(f"Gespeichert -> {out}")


if __name__ == "__main__":
    main()
