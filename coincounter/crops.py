"""Münzausschnitte aus einem Foto schneiden.

Wird von den Crop-Scripts (``scripts/prepare_*.py``) und von ``cnn_inference`` benutzt, damit das CNN
in der Pipeline genau solche Ausschnitte sieht wie im Training.
"""
import cv2


def square_crop(img, x, y, w, h, margin):
    """Quadratischer Ausschnitt um die Box (normierte YOLO-Koordinaten), Rand per Reflect aufgefüllt."""
    H, W = img.shape[:2]
    side = max(w * W, h * H) * (1 + margin)
    cx, cy = x * W, y * H
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = int(round(cx + side / 2)), int(round(cy + side / 2))
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    return img[y0:y1, x0:x1]
