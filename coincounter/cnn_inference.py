"""Classify coins in a photo from detector boxes (pipeline B: YOLO boxes + CNN).

YOLO (Ultralytics, ``save_txt=True, save_conf=True``) writes one line per
coin: ``cls cx cy w h conf`` with coordinates normalised to [0, 1] - the same
format as the dataset2 labels plus a confidence. This module cuts every box
out of the photo exactly like the training crops were cut
(``square_crop``) and lets the CNN decide the class.

Project : coincounter - Digital Image Processing group assignment (WS 2026)
Author  : Simen Cherubin
Date    : 2026-12-11
AI usage: implementation and debugging assisted by Claude (Anthropic);
          design decisions, review and testing by the author.
"""
import cv2
import torch
from PIL import Image

from coincounter.cnn_data import build_transforms
from coincounter.constants import CLASS_NAMES, CLASS_VALUES_CENT
from coincounter.crops import square_crop


def read_box_file(path):
    """Read a YOLO label / prediction file.

    Parameters
    ----------
    path : str or pathlib.Path
        Text file with lines ``cls cx cy w h [conf]``.

    Returns
    -------
    list of tuple
        ``(cx, cy, w, h, conf)`` per box, normalised coordinates. ``conf``
        is 1.0 for ground-truth label files without a confidence column.
        The YOLO class is ignored on purpose: the CNN decides the class.
    """
    boxes = []
    with open(path, encoding="utf-8") as file:
        for line in file:
            values = line.split()
            if not values:
                continue
            cx, cy, w, h = map(float, values[1:5])
            conf = float(values[5]) if len(values) > 5 else 1.0
            boxes.append((cx, cy, w, h, conf))
    return boxes


@torch.no_grad()
def classify_boxes(model, config, image_bgr, boxes, margin=0.1, device="cpu"):
    """Classify every detected coin of one photo with the CNN.

    Parameters
    ----------
    model : torch.nn.Module
        Trained classifier (see ``cnn_models.load_checkpoint``).
    config : dict
        Its training configuration (needs ``img_size``).
    image_bgr : numpy.ndarray
        Photo as loaded by ``cv2.imread`` (BGR, uint8). It must be the same
        image variant (raw or preprocessed) the boxes were detected on and
        the CNN was trained on.
    boxes : list of tuple
        ``(cx, cy, w, h, ...)`` normalised boxes, e.g. from ``read_box_file``.
    margin : float, optional
        Border around each box; must match the training crops (default 0.1).
    device : str, optional
        Device of the model.

    Returns
    -------
    list of dict
        Per box: ``class``, ``prob`` (CNN confidence), ``value_cent`` and
        ``probs`` (all class probabilities in CLASS_NAMES order).
    """
    if not boxes:
        return []
    transform = build_transforms(config["img_size"], train=False)
    batch = []
    for cx, cy, w, h, *_ in boxes:
        crop = square_crop(image_bgr, cx, cy, w, h, margin)
        # OpenCV stores BGR, the CNN was trained on RGB (PIL) - swap channels
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        batch.append(transform(Image.fromarray(crop_rgb)))

    model.eval()
    probs = torch.softmax(model(torch.stack(batch).to(device)), dim=1).cpu()
    results = []
    for prob in probs:
        idx = int(prob.argmax())
        results.append({"class": CLASS_NAMES[idx], "prob": float(prob[idx]),
                        "value_cent": CLASS_VALUES_CENT[CLASS_NAMES[idx]],
                        "probs": prob.tolist()})
    return results


def total_value_cent(results):
    """Sum the coin values of ``classify_boxes`` results (in cent)."""
    return sum(r["value_cent"] for r in results)
