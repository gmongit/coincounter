import cv2 as cv
from pathlib import Path 
import numpy as np 


def white_balance(img: np.ndarray) -> np.ndarray:
      f = img.astype(np.float32)
      means = f.reshape(-1, 3).mean(axis=0)
      gray = means.mean()
      gain = gray / np.maximum(means, 1e-6)
      out = f * gain
      return np.clip(out, 0, 255).astype(np.uint8)

def clahe_l(img: np.ndarray, clip_limit: float = 2.0, 
            tile_grid: tuple[int, int] = (8, 8)) -> np.ndarray:
      lab = cv.cvtColor(img, cv.COLOR_BGR2LAB)
      l, a, b = cv.split(lab)
      clahe = cv.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
      l = clahe.apply(l)
      return cv.cvtColor(cv.merge((l, a, b)), cv.COLOR_LAB2BGR) 


def preprocess(img: np.ndarray) -> np.ndarray:
      """BGR uint8 rein, BGR uint8 raus."""
      img = white_balance(img)
      img = clahe_l(img)
      return img


def load_image(path) -> np.ndarray:
      img = cv.imread(str(path))
      if img is None:
          raise FileNotFoundError(path)
      return preprocess(img)

    