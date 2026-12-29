"""Pipeline: Foto -> Vorverarbeitung -> Detektion -> Klassifikation -> Summe.

Detektor und Klassifikator sind austauschbare Funktionen:
    Detektor:       detect(img)          -> Liste von Coin
    Klassifikator:  classify(img, coins) -> dieselbe Liste, mit gesetztem cls/prob

Varianten (siehe VARIANTS):
    A  klassische Detektion + eigene Merkmale (Farbe, Größe)
    B  YOLO 1 Klasse        + CNN
    B2 wie B, ein Entscheidungsbaum verwirft Treffer ohne runden Münzrand (coin_filter.py)
    C  YOLO 8 Klassen, kein eigener Klassifikator nötig

Optional und in keiner Variante aktiv: Klassifikator "cnn_size" = CNN + Größenkorrektur (size_rescore.py)
"""
import warnings
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from coincounter.constants import CLASS_NAMES, CLASS_VALUES_CENT, ROOT
from coincounter.pre_processor import preprocess

YOLO_COIN_WEIGHTS = ROOT / "runs" / "yolo" / "coin_n" / "weights" / "best.pt"
YOLO_8_WEIGHTS = ROOT / "runs" / "yolo" / "coin8_n" / "weights" / "best.pt"
CNN_WEIGHTS = ROOT / "runs" / "cnn" / "e5_resnet_all3" / "best.pt"

# Variante -> (Detektor, Klassifikator)
VARIANTS = {
    "A": ("classic", "features"),
    "B": ("yolo", "cnn"),
    "B2": ("yolo_tree", "cnn"),
    "C": ("yolo8", "none"),
}

# Immer auf dem ganzen Foto. "none" ist Standard: YOLO und CNN sind auf Rohbildern trainiert,
# und classic_detect verbessert den Kontrast selbst.
PREPROCESSING = {
    "none": lambda img: img,
    "clahe": lambda img: preprocess(img, wb=False),
    "wb+clahe": lambda img: preprocess(img, wb=True),
}


@dataclass
class Coin:
    """Eine Münze; Box normiert auf [0, 1] wie im YOLO-Format."""
    cx: float
    cy: float
    w: float
    h: float
    conf: float = 1.0        # Konfidenz der Detektion
    cls: int | None = None   # Index in CLASS_NAMES, None = noch nicht klassifiziert
    prob: float | None = None  # Konfidenz der Klassifikation

    @property
    def name(self):
        return "coin" if self.cls is None else CLASS_NAMES[self.cls]

    def to_line(self):
        """Zeile 'cls cx cy w h conf'. Ohne Klasse steht 0, wie beim 1-Klassen-YOLO."""
        cls = 0 if self.cls is None else self.cls
        return f"{cls} {self.cx:.6f} {self.cy:.6f} {self.w:.6f} {self.h:.6f} {self.conf:.4f}"


def total_cent(coins):
    """Summe in Cent, None wenn mindestens eine Münze keine Klasse hat."""
    if any(c.cls is None for c in coins):
        return None
    return sum(CLASS_VALUES_CENT[c.name] for c in coins)


def require_weights(path):
    if not path.exists():
        raise FileNotFoundError(f"Modellgewichte fehlen: {path}")
    return path


# --- Detektoren ---------------------------------------------------------------------------------

def circle_to_coin(x, y, r, conf, W, H):
    """Kreis in Pixeln -> Coin. Am Bildrand abgeschnitten, wie die Label- und YOLO-Boxen."""
    x0, x1 = np.clip([x - r, x + r], 0, W) / W
    y0, y1 = np.clip([y - r, y + r], 0, H) / H
    return Coin(float(x0 + x1) / 2, float(y0 + y1) / 2, float(x1 - x0), float(y1 - y0), conf)


def make_classic_detector():
    from coincounter.classic_detect import detect_coins

    def detect(img):
        H, W = img.shape[:2]
        return [circle_to_coin(x, y, r, conf, W, H) for x, y, r, conf in detect_coins(img, with_conf=True)]
    return detect


def make_yolo_detector(weights, conf=0.25):
    from ultralytics import YOLO
    model = YOLO(require_weights(weights))
    # Über den Namen statt über die ID: beim 1-Klassen-Modell ist ID 0 "Münze", nicht 1c
    to_cls = {i: CLASS_NAMES.index(n) if n in CLASS_NAMES else None for i, n in model.names.items()}

    def detect(img):
        # agnostic_nms: sonst kann eine Münze mit zwei Klassen doppelt gezählt werden
        boxes = model.predict(img, conf=conf, agnostic_nms=True, device="cpu", verbose=False)[0].boxes
        coins = []
        for xywh, score, i in zip(boxes.xywhn.tolist(), boxes.conf.tolist(), boxes.cls.tolist()):
            cls = to_cls[int(i)]
            coins.append(Coin(*xywh, conf=score, cls=cls, prob=None if cls is None else score))
        return coins
    return detect


def make_filtered_detector(detect):
    """Detektor + Entscheidungsbaum gegen falsche Treffer auf Mustern."""
    from coincounter.coin_filter import filter_coins, load_tree
    tree = load_tree()
    return lambda img: filter_coins(img, detect(img), tree)


# --- Klassifikatoren ----------------------------------------------------------------------------

def make_cnn_classifier(weights, pre="none", use_size=False):
    """CNN; mit use_size werden die Klassen über die Münzgrößen im Foto korrigiert (size_rescore.py)."""
    try:
        from coincounter.cnn_inference import classify_boxes
        from coincounter.cnn_models import load_checkpoint
    except ModuleNotFoundError as e:
        raise RuntimeError(f"CNN-Code nicht vorhanden ({e.name}): Branch 'cnn' muss zuerst gemergt werden.") from e
    model, config = load_checkpoint(require_weights(weights))
    if (config.get("variant", "raw") == "raw") != (pre == "none"):
        warnings.warn(f"CNN wurde mit variant={config.get('variant')} trainiert, Vorverarbeitung ist aber '{pre}'.")

    def classify(img, coins):
        results = classify_boxes(model, config, img, [(c.cx, c.cy, c.w, c.h) for c in coins])
        for coin, res in zip(coins, results, strict=True):
            coin.cls, coin.prob = CLASS_NAMES.index(res["class"]), res["prob"]
        if use_size:
            from coincounter.size_rescore import rescore
            H, W = img.shape[:2]
            probs = rescore([res["probs"] for res in results], [max(c.w * W, c.h * H) for c in coins],
                            [c.cy * H / max(H, W) for c in coins])
            for coin, p in zip(coins, probs, strict=True):
                coin.cls, coin.prob = int(p.argmax()), float(p.max())
        return coins
    return classify


def make_feature_classifier():
    from coincounter.feature_classifier import classify_coins, load_model
    model = load_model()

    def classify(img, coins):
        H, W = img.shape[:2]
        circles = [(c.cx * W, c.cy * H, max(c.w * W, c.h * H) / 2) for c in coins]
        for coin, (cls, prob) in zip(coins, classify_coins(img, circles, model), strict=True):
            coin.cls, coin.prob = cls, prob
        return coins
    return classify


# --- Pipeline -----------------------------------------------------------------------------------

class Pipeline:
    """Lädt die Modelle einmal und kann dann beliebig viele Fotos auswerten."""

    def __init__(self, detector, classifier="none", pre="none", conf=0.25,
                 yolo_weights=None, cnn_weights=None):
        self.pre = PREPROCESSING[pre]

        if detector == "classic":
            self.detect = make_classic_detector()
        elif detector == "yolo":
            self.detect = make_yolo_detector(yolo_weights or YOLO_COIN_WEIGHTS, conf)
        elif detector == "yolo_tree":
            self.detect = make_filtered_detector(make_yolo_detector(yolo_weights or YOLO_COIN_WEIGHTS, conf))
        elif detector == "yolo8":
            self.detect = make_yolo_detector(yolo_weights or YOLO_8_WEIGHTS, conf)
        else:
            raise ValueError(f"Unbekannter Detektor: {detector}")

        if classifier == "none":
            self.classify = None
        elif classifier in ("cnn", "cnn_size"):
            self.classify = make_cnn_classifier(cnn_weights or CNN_WEIGHTS, pre, use_size=classifier == "cnn_size")
        elif classifier == "features":
            self.classify = make_feature_classifier()
        else:
            raise ValueError(f"Unbekannter Klassifikator: {classifier}")

    def run(self, img):
        """BGR-Bild (uint8) -> Liste von Coin."""
        img = self.pre(img)
        coins = self.detect(img)
        if self.classify and coins:
            coins = self.classify(img, coins)
        return coins


def draw_coins(img, coins):
    """Kopie des Bilds mit Boxen und Klassennamen."""
    out = img.copy()
    H, W = out.shape[:2]
    t = max(2, round(max(H, W) / 480))
    for c in coins:
        x0, y0 = int((c.cx - c.w / 2) * W), int((c.cy - c.h / 2) * H)
        x1, y1 = int((c.cx + c.w / 2) * W), int((c.cy + c.h / 2) * H)
        cv.rectangle(out, (x0, y0), (x1, y1), (0, 255, 0), t)
        pos = (x0 + t, y0 + 14 * t)
        cv.putText(out, c.name, pos, cv.FONT_HERSHEY_SIMPLEX, t * 0.4, (0, 0, 0), 3 * t)
        cv.putText(out, c.name, pos, cv.FONT_HERSHEY_SIMPLEX, t * 0.4, (255, 255, 255), t)
    return out
