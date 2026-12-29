"""Gemeinsame Kennzahlen für alle Varianten: Detektion, Klassifikation, Gesamtbetrag.

Arbeitet nur auf Listen von Coin (Vorhersage und Label), unabhängig vom Detektor/Klassifikator.
"""
from coincounter.constants import CLASS_NAMES
from coincounter.pipeline import Coin, total_cent


def read_labels(path):
    """YOLO-Labeldatei ('cls cx cy w h') -> Liste von Coin. Klassen-IDs wie in CLASS_NAMES."""
    coins = []
    for line in path.read_text().splitlines():
        if line.strip():
            cls, cx, cy, w, h = line.split()[:5]
            coins.append(Coin(float(cx), float(cy), float(w), float(h), cls=int(cls)))
    return coins


def iou(a, b):
    """Schnittfläche / Vereinigungsfläche zweier Boxen."""
    iw = min(a.cx + a.w / 2, b.cx + b.w / 2) - max(a.cx - a.w / 2, b.cx - b.w / 2)
    ih = min(a.cy + a.h / 2, b.cy + b.h / 2) - max(a.cy - a.h / 2, b.cy - b.h / 2)
    inter = max(iw, 0.0) * max(ih, 0.0)
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def match_coins(preds, labels, min_iou=0.5):
    """Ordnet Detektionen 1:1 den Labels zu, sicherste Detektion zuerst, ohne Blick auf die Klasse.

    Gibt (paare, falsche_treffer, uebersehen) zurück, paare = Liste von (pred, label).
    """
    open_labels = list(labels)
    pairs, false_pos = [], []
    for pred in sorted(preds, key=lambda c: -c.conf):
        best = max(range(len(open_labels)), key=lambda i: iou(pred, open_labels[i]), default=None)
        if best is not None and iou(pred, open_labels[best]) >= min_iou:
            pairs.append((pred, open_labels.pop(best)))
        else:
            false_pos.append(pred)
    return pairs, false_pos, open_labels


def evaluate_photo(name, preds, labels, min_iou=0.5):
    """Auswertung eines Fotos als dict. Beträge in Cent.

    misclassified und pred_cent sind None, wenn mindestens eine Detektion keine Klasse hat.
    """
    pairs, false_pos, missed = match_coins(preds, labels, min_iou)
    classified = all(p.cls is not None for p in preds)
    return {
        "name": name,
        "tp": len(pairs),
        "fp": len(false_pos),
        "fn": len(missed),
        "misclassified": sum(p.cls != t.cls for p, t in pairs) if classified else None,
        "true_cent": total_cent(labels),
        "pred_cent": total_cent(preds),
        "class_pairs": [(t.cls, p.cls) for p, t in pairs],  # (wahr, vorhergesagt)
    }


def ratio(a, b):
    """a / b, None wenn nicht definiert."""
    return a / b if b else None


def summarize(photos):
    """Kennzahlen über alle Fotos. Klassen- und Betragswerte sind None, wenn nicht klassifiziert wurde."""
    tp, fp, fn = (sum(p[k] for p in photos) for k in ("tp", "fp", "fn"))
    result = {
        "photos": len(photos), "coins": tp + fn,
        "tp": tp, "fp": fp, "fn": fn, "misclassified": None,
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "class_acc": None, "exact_rate": None, "flawless_rate": None, "mae_cent": None, "bias_cent": None,
        "confusion": None,
    }
    if any(p["pred_cent"] is None for p in photos):
        return result

    confusion = [[0] * len(CLASS_NAMES) for _ in CLASS_NAMES]  # Zeile = wahr, Spalte = vorhergesagt
    for p in photos:
        for true, pred in p["class_pairs"]:
            confusion[true][pred] += 1
    wrong = sum(p["misclassified"] for p in photos)
    errors = [p["pred_cent"] - p["true_cent"] for p in photos]
    result.update(
        misclassified=wrong,
        class_acc=ratio(tp - wrong, tp),
        exact_rate=ratio(sum(e == 0 for e in errors), len(photos)),
        # strenger als exact_rate: Fehler, die sich im Betrag zufällig aufheben, zählen hier
        flawless_rate=ratio(sum(p["fp"] + p["fn"] + p["misclassified"] == 0 for p in photos), len(photos)),
        mae_cent=ratio(sum(abs(e) for e in errors), len(photos)),
        bias_cent=ratio(sum(errors), len(photos)),
        confusion=confusion,
    )
    return result
