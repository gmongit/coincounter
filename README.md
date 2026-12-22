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
datasets/        # Rohdaten
data/            # generierte Daten (gitignored)
runs/            # Trainingsergebnisse (gitignored)
```

## Entscheidungsbaum gegen falsche Treffer (Variante B2)

YOLO hält Muster wie die Rauten von gestepptem Leder teilweise für Münzen. Variante `B2` prüft jede Detektion mit
einem kleinen Entscheidungsbaum (runder Rand, Farbabstand zur Umgebung), sonst ist sie gleich wie `B`:

```powershell
python -m scripts.count_coins <Bild/Ordner> --variant B2
python -m scripts.fit_coin_filter     # Baum neu lernen (nur dataset2 train) -> coincounter/coin_filter_tree.json
```

## Modellgewichte

Die trainierten Modelle liegen nicht im Git, sondern als Dateien an einem GitHub Release:

```powershell
python -m scripts.download_weights
```

Legt sie unter `runs/` ab, wo die Pipeline sie sucht. Vorhandene Dateien werden nur mit `--force` ersetzt.
