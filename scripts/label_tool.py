"""Kleines Label-Tool: Münzklassen zu Box-Vorschlägen vergeben, Boxen löschen oder neu zeichnen.

Lädt pro Bild labels/<bild>.txt, falls schon gelabelt, sonst proposals/<bild>.txt
(von scripts/propose_boxes.py). Gespeichert wird im YOLO-Format 'cls cx cy w h' nach labels/,
sobald jede Box eine Klasse hat.

Bedienung:
    Klick auf Box     auswählen (rechts vergrößert)
    1-8               Klasse: 1=1c 2=2c 3=5c 4=10c 5=20c 6=50c 7=1e 8=2e, springt zur nächsten offenen Box
    x / Rechtsklick   Box löschen (z. B. Fremdmünze, Fehlalarm)
    Ziehen            neue Box zeichnen (für übersehene Münzen)
    Tab               nächste Box
    n / Leertaste     speichern und nächstes Bild,  p  speichern und vorheriges Bild
    q / Esc           speichern und beenden

Tabelle photos.csv (falls vorhanden), wird mit gespeichert:
    k / z / g         Seite: Kopf / Zahl / gemischt
    f                 Fremdmünzen ja/nein
    b                 Blitz ja/nein
    w                 Winkel oben/schraeg
    u                 Untergrund durchschalten

Aufruf (aus dem Projekt-Root):  python -m scripts.label_tool datasets/testset [--start test_010]
"""
import argparse
import csv
import textwrap
from pathlib import Path

import cv2 as cv
import numpy as np

from coincounter.constants import CLASS_NAMES, CLASS_VALUES_CENT

WINDOW = "label_tool"
VIEW = 760          # Höhe der Bildanzeige in Pixeln
PANEL = 320         # Breite der Seitenleiste
MIN_DRAG = 10       # ab so vielen Pixeln gilt ein Klick als Ziehen
TABLE_FIELDS = ["untergrund", "blitz", "winkel", "seite", "fremdmuenzen"]  # im Tool editierbar
TOGGLES = {ord("f"): ("fremdmuenzen", ["ja", "nein"]), ord("b"): ("blitz", ["ja", "nein"]),
           ord("w"): ("winkel", ["oben", "schraeg"])}
SIDES = {ord("k"): "kopf", ord("z"): "zahl", ord("g"): "gemischt"}


def read_boxes(path):
    """Liste [cls, cx, cy, w, h]; cls = None bei Vorschlägen ohne Klasse."""
    boxes = []
    if path.exists():
        for line in path.read_text().splitlines():
            v = line.split()
            if len(v) == 5:
                boxes.append([int(v[0]), *map(float, v[1:])])
            elif len(v) == 4:
                boxes.append([None, *map(float, v)])
    return boxes


class Labeler:
    def __init__(self, dataset, start=None):
        self.images = sorted((dataset / "images").glob("*.jpg"))
        if not self.images:
            raise SystemExit(f"Keine Bilder in {dataset / 'images'}")
        self.labels = dataset / "labels"
        self.proposals = dataset / "proposals"
        self.labels.mkdir(exist_ok=True)
        self.table_path = dataset / "photos.csv"
        self.table, self.columns, self.backgrounds = {}, [], []
        if self.table_path.exists():
            with open(self.table_path, encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                self.columns = reader.fieldnames
                self.table = {row["image"]: row for row in reader}
            self.backgrounds = sorted({r["untergrund"] for r in self.table.values() if r["untergrund"]})
        if start:
            self.index = next((i for i, p in enumerate(self.images) if p.stem == start), 0)
        else:  # erstes noch nicht gelabeltes Bild, sonst erste unvollständige Tabellenzeile
            self.index = next((i for i, p in enumerate(self.images)
                               if not (self.labels / f"{p.stem}.txt").exists()), None)
            if self.index is None:
                self.index = next((i for i, p in enumerate(self.images)
                                   if any(not self.row(p).get(k, "x") for k in TABLE_FIELDS)), 0)
        self.drag_start = self.drag_now = None
        self.load()

    # --- Laden und Speichern ---------------------------------------------------------------------

    def load(self):
        path = self.images[self.index]
        self.img = cv.imread(str(path))
        self.H, self.W = self.img.shape[:2]
        self.scale = VIEW / self.H
        label = self.labels / f"{path.stem}.txt"
        self.boxes = read_boxes(label if label.exists() else self.proposals / f"{path.stem}.txt")
        self.selected = self.next_open(-1)
        self.message = "gelabelt, wird beim Verlassen neu gespeichert" if label.exists() else ""
        self.confirm_leave = False

    def row(self, path=None):
        """Tabellenzeile des (aktuellen) Bilds, leeres dict ohne Tabelle."""
        return self.table.get((path or self.images[self.index]).name, {})

    def save_table(self):
        if not self.table:
            return
        tmp = self.table_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, self.columns)
            writer.writeheader()
            writer.writerows(self.table.values())
        tmp.replace(self.table_path)

    def open_boxes(self):
        return [i for i, b in enumerate(self.boxes) if b[0] is None]

    def save(self):
        """Speichert nur, wenn jede Box eine Klasse hat. Gibt True zurück, wenn gespeichert."""
        if self.open_boxes():
            return False
        lines = "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in self.boxes)
        (self.labels / f"{self.images[self.index].stem}.txt").write_text(lines)
        return True

    def leave(self, step):
        """Bild wechseln. Mit offenen Boxen erst beim zweiten Versuch, dann ohne zu speichern."""
        self.save_table()
        if not self.save() and not self.confirm_leave:
            self.confirm_leave = True
            self.message = f"{len(self.open_boxes())} Box(en) ohne Klasse! Nochmal druecken = NICHT speichern"
            return
        new = self.index + step
        if 0 <= new < len(self.images):
            self.index = new
            self.load()
        else:
            self.confirm_leave = False
            self.message = "erstes Bild" if new < 0 else "letztes Bild erreicht"

    # --- Boxen -----------------------------------------------------------------------------------

    def to_view(self, b):
        _, cx, cy, w, h = b
        s = self.scale
        return (int((cx - w / 2) * self.W * s), int((cy - h / 2) * self.H * s),
                int((cx + w / 2) * self.W * s), int((cy + h / 2) * self.H * s))

    def box_at(self, x, y):
        """Kleinste Box unter dem Punkt (Anzeige-Koordinaten), sonst None."""
        hits = [(r[2] - r[0], i) for i, b in enumerate(self.boxes)
                for r in [self.to_view(b)] if r[0] <= x <= r[2] and r[1] <= y <= r[3]]
        return min(hits)[1] if hits else None

    def next_open(self, after):
        open_ = self.open_boxes()
        later = [i for i in open_ if i > after]
        return (later or open_ or [None])[0]

    def delete(self, i):
        if i is not None:
            del self.boxes[i]
            self.selected = self.next_open(i - 1)
            self.confirm_leave = False

    def on_mouse(self, event, x, y, flags, _):
        if x >= self.W * self.scale:  # Seitenleiste
            return
        if event == cv.EVENT_LBUTTONDOWN:
            self.drag_start = self.drag_now = (x, y)
        elif event == cv.EVENT_MOUSEMOVE and self.drag_start:
            self.drag_now = (x, y)
        elif event == cv.EVENT_LBUTTONUP and self.drag_start:
            (x0, y0), self.drag_start = self.drag_start, None
            if abs(x - x0) >= MIN_DRAG and abs(y - y0) >= MIN_DRAG:
                s = self.scale
                x0, x1 = sorted((x0 / s / self.W, x / s / self.W))
                y0, y1 = sorted((y0 / s / self.H, y / s / self.H))
                x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, 1), min(y1, 1)
                self.boxes.append([None, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0])
                self.selected = len(self.boxes) - 1
                self.confirm_leave = False
            else:
                self.selected = self.box_at(x, y)
        elif event == cv.EVENT_RBUTTONDOWN:
            self.delete(self.box_at(x, y))

    def on_key(self, key):
        """Gibt False zurück, wenn das Tool beendet werden soll."""
        if ord("1") <= key <= ord("8") and self.selected is not None:
            self.boxes[self.selected][0] = key - ord("1")
            self.selected = self.next_open(self.selected)
            self.confirm_leave = False
        elif key in (ord("x"), 8, 0x2E0000):  # x, Backspace, Entf
            self.delete(self.selected)
        elif key == 9 and self.boxes:  # Tab
            self.selected = 0 if self.selected is None else (self.selected + 1) % len(self.boxes)
        elif key in (ord("n"), ord(" ")):
            self.leave(+1)
        elif key == ord("p"):
            self.leave(-1)
        elif key in TOGGLES and self.row():
            field, values = TOGGLES[key]
            self.row()[field] = values[1] if self.row()[field] == values[0] else values[0]
        elif key in SIDES and self.row():
            self.row()["seite"] = SIDES[key]
        elif key == ord("u") and self.backgrounds and self.row():
            current = self.row()["untergrund"]
            k = self.backgrounds.index(current) + 1 if current in self.backgrounds else 0
            self.row()["untergrund"] = self.backgrounds[k % len(self.backgrounds)]
        elif key in (ord("q"), 27):
            self.save_table()
            if self.save() or self.confirm_leave:
                return False
            self.confirm_leave = True
            self.message = "Boxen ohne Klasse! Nochmal q = beenden ohne Speichern dieses Bilds"
        return True

    # --- Anzeige ---------------------------------------------------------------------------------

    def render(self):
        view = cv.resize(self.img, None, fx=self.scale, fy=self.scale, interpolation=cv.INTER_AREA)
        for i, b in enumerate(self.boxes):
            x0, y0, x1, y1 = self.to_view(b)
            color = (0, 0, 255) if i == self.selected else (0, 200, 0) if b[0] is not None else (0, 255, 255)
            cv.rectangle(view, (x0, y0), (x1, y1), color, 3 if i == self.selected else 2)
            text = "?" if b[0] is None else CLASS_NAMES[b[0]]
            cv.putText(view, text, (x0 + 3, y0 + 20), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv.putText(view, text, (x0 + 3, y0 + 20), cv.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if self.drag_start:
            cv.rectangle(view, self.drag_start, self.drag_now, (255, 0, 255), 2)

        panel = np.full((VIEW, PANEL, 3), 40, np.uint8)
        if self.selected is not None:  # gewählte Münze vergrößert
            _, cx, cy, w, h = self.boxes[self.selected]
            side = max(w * self.W, h * self.H) * 1.3
            x0, y0 = int(cx * self.W - side / 2), int(cy * self.H - side / 2)
            crop = self.img[max(y0, 0):max(y0 + int(side), 1), max(x0, 0):max(x0 + int(side), 1)]
            if crop.size:
                panel[10:PANEL - 10, 10:PANEL - 10] = cv.resize(crop, (PANEL - 20, PANEL - 20))
        done = sum(1 for p in self.images if (self.labels / f"{p.stem}.txt").exists())
        lines = [f"{self.images[self.index].name}  ({self.index + 1}/{len(self.images)})",
                 f"gelabelte Bilder: {done}", f"Boxen: {len(self.boxes)}, offen: {len(self.open_boxes())}"]
        if not self.open_boxes():
            cent = sum(CLASS_VALUES_CENT[CLASS_NAMES[b[0]]] for b in self.boxes)
            lines.append(f"Summe Labels: {cent // 100},{cent % 100:02d} EUR")
        lines += ["", "1=1c 2=2c 3=5c 4=10c", "5=20c 6=50c 7=1e 8=2e", "x/Rechtsklick: loeschen",
                  "Ziehen: neue Box  Tab: naechste", "n: weiter  p: zurueck  q: Ende"]
        if self.row():
            lines += ["", "Tabelle:"]
            keys = {"untergrund": "u", "blitz": "b", "winkel": "w", "seite": "k/z/g", "fremdmuenzen": "f"}
            lines += [f" [{keys[k]}] {k}: {self.row()[k] or '---'}" for k in TABLE_FIELDS]
        for k, line in enumerate(lines):
            cv.putText(panel, line, (10, PANEL + 22 + 21 * k), cv.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
        for k, line in enumerate(textwrap.wrap(self.message, 38)):
            cv.putText(panel, line, (10, VIEW - 50 + 20 * k), cv.FONT_HERSHEY_SIMPLEX, 0.45, (80, 160, 255), 1)
        return np.hstack([view, panel])


def main():
    ap = argparse.ArgumentParser(description="Münzklassen zu Boxen vergeben")
    ap.add_argument("dataset", type=Path, help="Ordner mit images/ und proposals/")
    ap.add_argument("--start", help="Bildname ohne Endung, z. B. test_010")
    args = ap.parse_args()

    tool = Labeler(args.dataset, args.start)
    cv.namedWindow(WINDOW, cv.WINDOW_AUTOSIZE)
    cv.setMouseCallback(WINDOW, tool.on_mouse)
    while True:
        cv.imshow(WINDOW, tool.render())
        key = cv.waitKeyEx(30)
        if cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1:  # Fenster geschlossen
            tool.save()
            tool.save_table()
            break
        if key != -1 and not tool.on_key(key & 0xFFFF if key < 0x10000 else key):
            break
    cv.destroyAllWindows()
    done = sum(1 for p in tool.images if (tool.labels / f"{p.stem}.txt").exists())
    print(f"{done}/{len(tool.images)} Bilder gelabelt -> {tool.labels}")


if __name__ == "__main__":
    main()
