"""YOLO auf dataset2 fine-tunen, mit einer Klasse ("coin") oder mit allen 8 Münzklassen.

Aufruf (aus dem Projekt-Root):
    python -m scripts.train_yolo_detect train   [--classes 1|8] [--name ...] [--epochs 60] [--model yolo11n.pt]
    python -m scripts.train_yolo_detect val     [--classes 1|8] [--name ...]
    python -m scripts.train_yolo_detect predict [--classes 1|8] --source <Bild/Ordner> [--name ...] [--conf 0.25]

Ohne --name heißt der Lauf coin_n (1 Klasse) bzw. coin8_n (8 Klassen).
"""
import argparse

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from coincounter.constants import DATASETS, ROOT

DATA_YAML = DATASETS / "dataset2" / "data.yaml"
RUNS = ROOT / "runs" / "yolo"
DEFAULT_NAMES = {1: "coin_n", 8: "coin8_n"}

# Augmentierung und Geduld je nach Klassenzahl
TRAIN_ARGS = {
    # Nur finden: Spiegeln ist erlaubt
    1: dict(patience=15, flipud=0.5, fliplr=0.5),
    # Wert erkennen: kein Spiegeln (Ziffern), dafür Drehung im Rot90Trainer
    8: dict(patience=30, flipud=0.0, fliplr=0.0),
}


def rotate_boxes(boxes, k):
    """Normierte (cx, cy, w, h)-Boxen, passend zu torch.rot90(img, k, (1, 2)) auf quadratischem Bild."""
    for _ in range(k):
        x, y, w, h = boxes.unbind(1)
        boxes = torch.stack([y, 1 - x, h, w], dim=1)
    return boxes


class Rot90Trainer(DetectionTrainer):
    """Dreht jedes Trainingsbild zufällig um 0/90/180/270°. Anders als bei degrees bleiben die Boxen exakt."""

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        for i, k in enumerate(torch.randint(0, 4, (len(batch["img"]),)).tolist()):
            batch["img"][i] = torch.rot90(batch["img"][i], k, (1, 2))
            mask = batch["batch_idx"] == i
            batch["bboxes"][mask] = rotate_boxes(batch["bboxes"][mask], k)
        return batch


def best_weights(name):
    """Pfad zu den besten Gewichten eines Trainingslaufs."""
    return RUNS / name / "weights" / "best.pt"


def load_trained(name):
    weights = best_weights(name)
    if not weights.exists():
        raise SystemExit(f"Keine Gewichte gefunden: {weights}\nZuerst 'train --name {name}' ausführen.")
    return YOLO(weights)


def train(args):
    # Sonst legt Ultralytics still "<name>2" an, und val/predict nutzen weiter das alte Modell
    if (RUNS / args.name).exists():
        raise SystemExit(f"Lauf existiert schon: {RUNS / args.name}\nAnderen --name wählen oder Ordner löschen.")

    model = YOLO(args.model)
    model.train(
        trainer=Rot90Trainer if args.classes == 8 else None,
        data=str(DATA_YAML),
        single_cls=args.classes == 1,  # True: alle 8 Münzklassen -> eine Klasse
        epochs=args.epochs,
        imgsz=640,
        batch=8,
        device="cpu",
        workers=0,        # vermeidet Probleme mit Hintergrundprozessen unter Windows
        degrees=0,        # Drehen würde die Boxen vergrößern (bis 41 %)
        seed=42,
        project=str(RUNS),
        name=args.name,
        **TRAIN_ARGS[args.classes],
    )


def evaluate(args):
    model = load_trained(args.name)
    metrics = model.val(data=str(DATA_YAML), single_cls=args.classes == 1, split="val",
                        project=str(RUNS), name=f"{args.name}_val", exist_ok=True)
    print(f"Precision: {metrics.box.mp:.3f}")
    print(f"Recall:    {metrics.box.mr:.3f}")
    print(f"mAP50:     {metrics.box.map50:.3f}")
    if args.classes == 8:
        print("Klasse  Precision  Recall  mAP50")
        for i, c in enumerate(metrics.box.ap_class_index):
            p, r, ap50, _ = metrics.box.class_result(i)
            print(f"{model.names[int(c)]:6s}  {p:9.3f}  {r:6.3f}  {ap50:5.3f}")


def predict(args):
    model = load_trained(args.name)
    # exist_ok bleibt aus: save_txt hängt an vorhandene Dateien an, das gäbe doppelte Boxen
    model.predict(source=args.source, conf=args.conf, save=True, save_txt=True, save_conf=True,
                  project=str(RUNS), name=f"{args.name}_predict")


def main():
    parser = argparse.ArgumentParser(description="YOLO-Münzdetektor trainieren, auswerten, anwenden")
    sub = parser.add_subparsers(dest="command", required=True)

    # --classes und --name brauchen alle drei Subcommands
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--classes", type=int, choices=[1, 8], default=1,
                        help="1 = nur 'coin' finden, 8 = auch den Münzwert erkennen")
    common.add_argument("--name", help="Name des Trainingslaufs unter runs/yolo/ (Standard: coin_n bzw. coin8_n)")

    p_train = sub.add_parser("train", parents=[common], help="Modell fine-tunen")
    p_train.add_argument("--model", default="yolo11n.pt", help="vortrainiertes Startmodell")
    p_train.add_argument("--epochs", type=int, default=60)
    p_train.set_defaults(func=train)

    p_val = sub.add_parser("val", parents=[common], help="Precision/Recall/mAP50 auf dem Val-Split")
    p_val.set_defaults(func=evaluate)

    p_predict = sub.add_parser("predict", parents=[common], help="Münzen in Bildern erkennen")
    p_predict.add_argument("--source", required=True, help="Bild, Ordner oder Video")
    p_predict.add_argument("--conf", type=float, default=0.25, help="minimale Konfidenz")
    p_predict.set_defaults(func=predict)

    args = parser.parse_args()
    args.name = args.name or DEFAULT_NAMES[args.classes]
    args.func(args)


if __name__ == "__main__":
    main()
