# coincounter

Gruppenprojekt Image Processing: Gesamtwert einer Ansammlung von Euromünzen aus einem Foto bestimmen –
robust gegenüber unterschiedlichen Aufnahmebedingungen (Licht, Untergrund, Abstand).

## Setup

Python 3.13 (3.14+ wird von PyTorch evtl. noch nicht unterstützt).

```powershell
# Windows
py -3.13 -m venv .venv            # oder: <Pfad zu python3.13.exe> -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# Linux / macOS
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installiert die **CPU-Version** von PyTorch. Mit NVIDIA-GPU vorher die passende
CUDA-Version von torch/torchvision installieren (https://pytorch.org/get-started/locally/).

## Daten

Die Datensätze sind **nicht im Repo** (`datasets/` ist gitignored) und müssen manuell nach `datasets/` geholt werden:

| Ordner | Quelle | Lizenz |
|---|---|---|
| `datasets/coins-dataset` | https://github.com/kaa/coins-dataset (`git clone` nach `datasets/`) | MIT |
| `datasets/dataset2` | https://www.kaggle.com/datasets/janstaffa/euro-coins-dataset (Download entpacken nach `datasets/dataset2/`, sodass `images/` und `labels/` direkt darin liegen) | Apache 2.0 |
| `datasets/euro_small` | https://universe.roboflow.com/hlcv2023finalproject/small-object-detection-for-euro-coins/dataset/5 ("Small object detection for euro coins", Version 5). Kostenloser Roboflow-Account nötig: *Download Dataset* → Format **YOLOv8** → *Download zip to computer*, ZIP nach `datasets/euro_small/` entpacken, sodass `train/ valid/ test/` und `data.yaml` direkt darin liegen | Public Domain |

Erwartete Struktur:

```
datasets/
├── coins-dataset/          # github: Einzelmünz-Crops, nach Klassen sortiert (Klassifikation)
│   └── classified/{train,test}/{1c,2c,5c,10c,20c,50c,1e,2e}/
├── dataset2/               # 150 Fotos, YOLO-Labels (Detection)
│   ├── images/  labels/
│   ├── data.yaml           # generiert
│   └── train.txt val.txt   # generiert (fester Split, seed 42)
└── euro_small/             # 1579 Fotos 512x512, YOLO-Labels (Roboflow-Export)
    ├── data.yaml           # mitgeliefert, Klassen ALPHABETISCH (0=1c, 1=1€, 2=10c, ...)
    └── {train,valid,test}/{images,labels}/
```

**Achtung euro_small:** Die Klassen-IDs dort sind alphabetisch sortiert und passen **nicht** zu unseren IDs
unten. `scripts/prepare_euro_small_crops.py` rechnet sie über den Klassennamen um. Für YOLO-Training mit
diesen Daten müssten die Labels ebenfalls umgerechnet werden.

**Klassen-IDs in dataset2** (nicht mitgeliefert, aus Einzelmünzbildern rekonstruiert und per Crop-Kontrolle bestätigt):

| ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|----|----|----|----|-----|-----|-----|----|----|
|    | 1c | 2c | 5c | 10c | 20c | 50c | 1€ | 2€ |

Definiert in `coincounter/constants.py`.

### Daten vorbereiten

```powershell
python -m scripts.prepare_dataset2
```

Erzeugt `datasets/dataset2/data.yaml` + Train/Val-Split (80/20) und schneidet alle gelabelten Münzen nach
`data/crops/dataset2/{train,val}/<klasse>/` aus – gleiche Struktur wie `coins-dataset/classified`, sodass beide
Datensätze gemeinsam für einen Klassifikator verwendet werden können. Der Crop-Split folgt dem Bild-Split
(kein Leakage).

```powershell
python -m scripts.prepare_euro_small_crops
```

Schneidet die Münzen aus euro_small nach `data/crops/euro_small/{train,val,test}/<klasse>/` aus
(Roboflow-Split übernommen, Klassen-IDs auf unsere Reihenfolge umgerechnet).

## Projektstruktur

```
coincounter/     # Python-Package (gemeinsamer Code, Konstanten)
scripts/         # ausführbare Scripts, Aufruf mit  python -m scripts.<name>
tests/           # Unit-Tests (pytest)
results/cnn/     # Kennzahlen und Kurven der CNN-Läufe
report/          # Projektbericht (LaTeX)
presentation/    # Präsentation
datasets/        # Rohdaten (gitignored)
data/            # generierte Daten (gitignored)
runs/            # Gewichte, Trainings- und Auswertungsergebnisse (gitignored)
```

Alle Aufrufe unten laufen aus dem Projekt-Root (dem Ordner mit dieser README) mit aktivierter venv.

## Varianten

Jede Variante findet zuerst die Münzen (Detektion), bestimmt dann ihren Wert (Klassifikation) und summiert.

| Variante | Detektion | Klassifikation | Nötige Gewichte |
|---|---|---|---|
| **A** | klassisch: Hough-Kreise + Kantenprüfung (`classic`) | Farbe und relative Größe (`features`) | keine |
| **B** | YOLO, 1 Klasse „coin“ (`yolo`) | CNN, ResNet-18 (`cnn`) | `yolo`, `cnn` |
| **B2** | wie B, danach Entscheidungsbaum (`yolo_tree`) | wie B (`cnn`) | `yolo`, `cnn` |
| **C** | YOLO, 8 Klassen (`yolo8`) | keine eigene, YOLO liefert den Wert mit | `yolo8` |

**Zu B2:** YOLO hält Muster wie die Rauten von gestepptem Leder teilweise für Münzen. B2 prüft deshalb jede Detektion
mit einem kleinen Entscheidungsbaum (runder Rand, Farbabstand zur Umgebung). Fremdmünzen sortiert er
absichtlich nicht aus, denn auch sie sind rund.

Die Zuordnung steht in `VARIANTS` in `coincounter/pipeline.py`. Die Namen in Klammern lassen sich auch frei
kombinieren, z. B. klassische Detektion + CNN (siehe unten).

## Modellgewichte

Die trainierten Modelle liegen nicht im Git, sondern als Dateien an einem GitHub Release:

```powershell
python -m scripts.download_weights
```

Legt sie unter `runs/` ab, wo die Pipeline sie sucht. Vorhandene Dateien werden nur mit `--force` ersetzt.
Einzelne Modelle: Namen anhängen (`cnn`, `yolo`, `yolo8`), z. B. `python -m scripts.download_weights cnn`.

## Betrag bestimmen (`count_coins`)

```powershell
python -m scripts.count_coins <Bild/Ordner> --variant B2
python -m scripts.count_coins <Bild/Ordner> --variant B2 --out ausgabe           # zusätzlich Dateien speichern
python -m scripts.count_coins <Bild/Ordner> --detector classic --classifier cnn  # frei kombiniert
python -m scripts.count_coins <Bild/Ordner> --detector classic                   # nur zählen, ohne Betrag
```

Quelle ist ein Bild, ein Ordner (`.jpg`, `.jpeg`, `.png`) oder eine `.txt`-Liste mit Bildpfaden relativ zur Liste.
Pro Foto erscheint eine Zeile in dieser Form: `foto.jpg: 3 Münzen (1x 20c, 2x 1e) = 2,20 €`.

| Option | Bedeutung |
|---|---|
| `--variant` | `A`, `B`, `B2` oder `C`. Entweder `--variant` oder `--detector` ist Pflicht, beides zusammen geht nicht |
| `--detector` | `classic`, `yolo`, `yolo_tree`, `yolo8` |
| `--classifier` | `none` (Standard), `features`, `cnn`, `cnn_size` (CNN + Größenkorrektur, noch nicht abgestimmt); nur zusammen mit `--detector` |
| `--pre` | Vorverarbeitung: `none` (Standard), `clahe`, `wb+clahe` |
| `--conf` | minimale YOLO-Konfidenz (Standard 0.25) |
| `--yolo-weights`, `--cnn-weights` | andere Gewichte, z. B. aus einem eigenen Training |
| `--out` | Ordner für `<name>.txt` (`cls cx cy w h conf` pro Münze) und `<name>.jpg` mit eingezeichneten Boxen |

**Achtung:** Für `--out` nicht den Bilderordner selbst angeben, sonst werden die Originale (`.jpg`) überschrieben.

## Varianten vergleichen (`evaluate`)

```powershell
python -m scripts.evaluate                                        # A B B2 C auf dataset2 val
python -m scripts.evaluate --systems classic yolo classic+cnn C   # eigene Auswahl
python -m scripts.evaluate --images datasets/testset/images --systems A B B2 C classic+cnn --name testset_neu
```

Ein System ist eine Variante oder `<detektor>[+<klassifikator>]`. Die Labels (YOLO-Format, IDs wie oben) werden im
Ordner `labels/` neben dem Bilderordner gesucht, sonst mit `--labels` angeben. Eine Münze gilt als gefunden, wenn die
Box ein Label mit IoU ≥ 0,5 überdeckt (`--iou`). Systeme mit fehlenden Gewichten werden mit Hinweis übersprungen.
`--pre`, `--conf`, `--yolo-weights` und `--cnn-weights` wie bei `count_coins`; Gewichte für `yolo8` hier mit
`--yolo8-weights`.

Neben der Tabelle in der Konsole entstehen in `runs/eval/<name>/` (Standard: `val`, wird überschrieben; mit `--images` ist
`--name` Pflicht):

- `results.json`: alle Kennzahlen inkl. Verwechslungsmatrix (Zeile = wahr, Spalte = erkannt)
- `photos.csv`: eine Zeile pro System und Foto, zum Finden der Fehlerbilder

## Eigene Fotos labeln (`label_tool`)

Die Fotos als `.jpg` nach `datasets/<name>/images/` legen, dann:

```powershell
python -m scripts.propose_boxes datasets/<name>   # Box-Vorschläge -> proposals/ (braucht yolo-Gewichte)
python -m scripts.label_tool datasets/<name>      # Klassen vergeben -> labels/
```

`propose_boxes` schlägt nur Boxen vor, die Klassen vergibt ein Mensch. Das Tool öffnet das erste Bild ohne Label, mit
`--start <Bildname ohne Endung>` ein bestimmtes.

| Eingabe | Wirkung |
|---|---|
| Klick auf Box / `Tab` | Box auswählen / nächste Box |
| `1` bis `8` | Klasse: 1c, 2c, 5c, 10c, 20c, 50c, 1€, 2€; springt zur nächsten offenen Box |
| `x` / Rechtsklick | Box löschen (Fehlalarm, Fremdmünze) |
| Ziehen | neue Box zeichnen |
| `n` oder Leertaste / `p` | speichern und nächstes / vorheriges Bild |
| `q` / `Esc` | speichern und beenden |

Labels werden nur gespeichert, wenn jede Box eine Klasse hat. Liegt im Datensatz eine `photos.csv`, lassen sich auch die
Aufnahmebedingungen setzen: `k`/`z`/`g` Kopf/Zahl/gemischt, `f` Fremdmünzen, `b` Blitz, `w` Winkel, `u` Untergrund.

## Training

Für die Nutzung nicht nötig, die fertigen Gewichte gibt es per Download. Voraussetzung ist `prepare_dataset2` (siehe oben).

**YOLO** (dataset2, trainiert auf der CPU):

```powershell
python -m scripts.train_yolo_detect train --name coin_neu                            # 1 Klasse (B, B2)
python -m scripts.train_yolo_detect train --classes 8 --epochs 100 --name coin8_neu  # 8 Klassen (C)
python -m scripts.train_yolo_detect val --name coin_neu                              # Precision/Recall/mAP50 auf val
```

Ohne `--name` heißen die Läufe `coin_n` und `coin8_n`. Existiert der Ordner schon (auch durch `download_weights`),
bricht das Training ab. Bei `val` mit 8 Klassen ebenfalls `--classes 8` angeben.

**CNN** (nutzt eine CUDA-GPU, falls vorhanden). Einstellungen des finalen Modells `e5_resnet_all3`; braucht zusätzlich
`coins-dataset` und die Ausschnitte aus `prepare_euro_small_crops`:

```powershell
python -m scripts.train_cnn --model resnet18 --train-sources dataset2 coins euro_small --val-sources dataset2 euro_small --workers 4 --name resnet_neu
python -m scripts.eval_cnn resnet_neu     # nur der Klassifikator, auf Ausschnitten aus den Label-Boxen
```

**Achtung:** `train_cnn` überschreibt einen vorhandenen Lauf mit gleichem Namen ohne Rückfrage.
Ergebnisse der CNN-Läufe: [`results/cnn/README.md`](results/cnn/README.md).

**Farbmodell (A) und Entscheidungsbaum (B2)**, beide nur auf dataset2 train gelernt:

```powershell
python -m scripts.fit_features        # -> coincounter/feature_model.json
python -m scripts.fit_coin_filter     # -> coincounter/coin_filter_tree.json (braucht yolo-Gewichte)
```

Beide ersetzen die Modelldatei im Repo direkt.

Eigene Gewichte ausprobieren, ohne die vorhandenen zu ersetzen:

```powershell
python -m scripts.evaluate --systems B --yolo-weights runs/yolo/coin_neu/weights/best.pt --cnn-weights runs/cnn/resnet_neu/best.pt --name eigenes_training
```

## Tests

```powershell
python -m pytest tests -q
```

Prüft CNN-Code, Entscheidungsbaum und Kennzahlen mit künstlichen Bildern und Werten. Datensätze, Gewichte und Internet
sind nicht nötig.

## Ergebnisse auf dem eigenen Testset

64 selbst aufgenommene Fotos mit 497 Euromünzen: 5 Untergründe, mit/ohne Blitz, Draufsicht/schräg, Kopf-/Zahlseite,
9 Fotos mit Fremdmünzen (nicht gelabelt). Rohbilder ohne Vorverarbeitung, YOLO-Konfidenz ab 0,25.

Am 29.12.2026 berichtigt (drei doppelte Fotos entfernt, falsche Labels korrigiert) und mit unveränderten Modellen neu
ausgewertet, siehe [`report/testset_berichtigung.md`](report/testset_berichtigung.md).

| System | Falsche Treffer | Übersehen | Precision | Recall | Klasse richtig | Betrag exakt | Mittlerer Fehler | Bias |
|---|---|---|---|---|---|---|---|---|
| A | 19 | 73 | 0,96 | 0,85 | 66,5 % | 9/64 (14,1 %) | 52 ct | −15 ct |
| B | 49 | 0 | 0,91 | 1,00 | 80,1 % | 24/64 (37,5 %) | 75 ct | +63 ct |
| B2 | 20 | 1 | 0,96 | 1,00 | 80,0 % | 26/64 (40,6 %) | 46 ct | +31 ct |
| C | 25 | 7 | 0,95 | 0,99 | 44,9 % | 6/64 (9,4 %) | 76 ct | +33 ct |
| klassisch + CNN | 19 | 73 | 0,96 | 0,85 | 82,8 % | 23/64 (35,9 %) | 60 ct | −3 ct |

„Klasse richtig“ zählt nur gefundene Münzen. Mittlerer Fehler = mittlere absolute Abweichung des Betrags pro Foto,
Bias = mittlere Abweichung mit Vorzeichen (positiv: Betrag zu hoch).

- **B2 hat die meisten exakten Fotos und den kleinsten mittleren Fehler.** Der Vergleich mit B ist aber nicht ganz
  unabhängig: Der Baum ist ohne Testfotos gelernt, seine Merkmale wurden jedoch erst gewählt, als die Fehltreffer im
  Testset bekannt waren. A, B, C und klassisch + CNN wurden einmal am Ende ausgewertet und nach der
  Berichtigung des Testsets ohne Änderung an den Modellen noch einmal.
- **Der Engpass ist die Klassifikation.** B und B2 finden praktisch alle Münzen, ordnen aber etwa jede fünfte falsch ein.
- **Fremdmünzen werden als Euro gezählt.** Kein System trifft den Betrag auf einem der 9 Fotos mit Fremdmünzen.
- **dataset2 val ist zu optimistisch** (30 Fotos, auch zur Modellauswahl benutzt): Dort liegt „Klasse richtig“ bei
  75,0 % (A), 100 % (B und B2) und 94,5 % (C).

Einfluss der Aufnahme (Auswahl):

| Bedingung | Fotos | Recall klassisch (A) | Klasse richtig (B) | Betrag exakt (B) |
|---|---|---|---|---|
| Draufsicht | 45 | 0,97 | 82 % | 49 % |
| schräg | 19 | 0,65 | 76 % | 11 % |
| Zahlseite | 36 | 0,83 | 94 % | 64 % |
| Kopfseite | 26 | 0,88 | 68 % | 4 % |
| nur eine Münze | 14 | 1,00 | 100 % | 100 % |

Testset und Rohergebnisse liegen nicht im Repo, da `datasets/` und `runs/` gitignored sind. Lokal stammen die Zahlen aus
`runs/eval/testset_berichtigt/` (alle Systeme, Aufschlüsselung), vor der Berichtigung aus `testset_final/` und `tree_test_B2/`, sowie
`runs/eval/main_a_b_c/` und `runs/eval/tree_val/` (val). Ausführliche Auswertung: [`report/main_korrigiert.pdf`](report/main_korrigiert.pdf), alter Stand: [`report/main.pdf`](report/main.pdf).
