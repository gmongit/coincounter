import sys
import cv2 as cv
import numpy as np
from coincounter.pre_processor import white_balance, clahe_l

path = sys.argv[1] if len(sys.argv) > 1 else "datasets/dataset2/images/001.jpg"
img = cv.imread(path)
assert img is not None, f"Bild nicht gefunden: {path}"

wb = white_balance(img)
cl = clahe_l(wb)

# 1) Typ und Form müssen erhalten bleiben
for name, x in [("wb", wb), ("clahe", cl)]:
    assert x.dtype == np.uint8 and x.shape == img.shape, f"{name}: {x.dtype} {x.shape}"

# 2) Gray-World: Kanal-Mittelwerte sollten danach fast gleich sein
print("Mittel BGR vorher :", img.reshape(-1, 3).mean(0).round(1))
print("Mittel BGR nachher:", wb.reshape(-1, 3).mean(0).round(1))

# 3) CLAHE: L-Kontrast hoch, a/b (Farbe) fast unverändert
lab_wb = cv.cvtColor(wb, cv.COLOR_BGR2LAB).reshape(-1, 3)
lab_cl = cv.cvtColor(cl, cv.COLOR_BGR2LAB).reshape(-1, 3)
lap = lambda L: cv.Laplacian(L, cv.CV_64F).var()
print("Laplace-Var vorher/nachher:", round(lap(lab_wb[:,0].reshape(img.shape[:2])), 1),
round(lap(lab_cl[:, 0].reshape(img.shape[:2])), 1))
print("a,b-Mittel vorher    :", lab_wb[:, 1:].mean(0).round(1))
print("a,b-Mittel nachher   :", lab_cl[:, 1:].mean(0).round(1))

# 4) Visuell: original | white balance | clahe (verkleinert)
vis = np.hstack([img, wb, cl])
scale = 1600 / vis.shape[1]
cv.imshow("original | wb | clahe", cv.resize(vis, None, fx=scale, fy=scale))
cv.waitKey(0)
cv.destroyAllWindows()
