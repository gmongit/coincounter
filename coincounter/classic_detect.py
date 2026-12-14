"""Klassische Münz-Detektion (ohne Lernen): Kreiskandidaten suchen, dann prüfen.

1. Kandidaten, je nach Methode:
   "alt"         HOUGH_GRADIENT_ALT (Standard, auf dataset2 am besten)
   "hough_arcs"  Verfahren aus dem Individual Assignment: klassisches Hough plus Kreise, die an
                 Stücke von Canny-Konturen gefittet werden (für teilweise verdeckte Münzränder)
2. Prüfen: Welcher Anteil des Umfangs liegt auf einer radial ausgerichteten Kante? (= conf)
3. Überlappungen entfernen: Münzen liegen nebeneinander, der besser belegte Kreis gewinnt.

Alle Pixelwerte beziehen sich auf die Arbeitsgröße WORK_SIZE (längere Bildseite).
"""
import cv2 as cv
import numpy as np

WORK_SIZE = 960  # entspricht der Auflösung von dataset2 (960x720)
CANNY = (50, 120)
# Mindest-conf je Methode, eingestellt auf dem Train-Split von dataset2
MIN_CONF = {"alt": 0.3, "hough_arcs": 0.5}


def to_gray(img):
    """BGR -> kontrastverstärktes, geglättetes Graustufenbild."""
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return cv.medianBlur(clahe.apply(gray), ksize=7)


def _as_list(circles):
    """HoughCircles-Ergebnis -> Liste von (x, y, r), leer wenn nichts gefunden."""
    if circles is None:
        return []
    return [tuple(float(v) for v in c[:3]) for c in circles.reshape(-1, circles.shape[-1])]


def detect_hough(gray, min_r, max_r, param1=90, param2=90, min_dist=70):
    """Klassisches Hough. param2 = nötige Stimmenzahl."""
    return _as_list(cv.HoughCircles(gray, cv.HOUGH_GRADIENT, dp=1.2, minDist=min_dist,
                                    param1=param1, param2=param2, minRadius=min_r, maxRadius=max_r))


def detect_hough_alt(gray, min_r, max_r, param1=300, param2=0.7, min_dist=40):
    """Genauere Hough-Variante. param2 = Kreisgüte zwischen 0 und 1."""
    return _as_list(cv.HoughCircles(gray, cv.HOUGH_GRADIENT_ALT, dp=1.5, minDist=min_dist,
                                    param1=param1, param2=param2, minRadius=min_r, maxRadius=max_r))


def fit_circle(points):
    """Algebraischer Least-Squares-Kreisfit (Kasa) für ein (N, 2)-Array.

    Gibt (x, y, r, fehler) zurück, fehler = mittlere Abweichung vom Kreis in px.
    """
    x, y = points[:, 0].astype(float), points[:, 1].astype(float)
    # x² + y² + D·x + E·y + F = 0 -> lineares Gleichungssystem
    A = np.column_stack([x, y, np.ones_like(x)])
    D, E, F = np.linalg.lstsq(A, -(x**2 + y**2), rcond=None)[0]
    cx, cy = -D / 2, -E / 2
    r = np.sqrt(max(cx**2 + cy**2 - F, 0.0))
    fehler = np.mean(np.abs(np.hypot(x - cx, y - cy) - r))
    return cx, cy, r, fehler


def split_contour(pts, seg_len, step):
    """Schneidet eine Kontur in überlappende Stücke der Länge seg_len."""
    return [pts[i:i + seg_len] for i in range(0, len(pts) - seg_len + 1, step)]


def cluster_circles(cands, dist, min_support):
    """Fasst Kreise mit ähnlichem Mittelpunkt zusammen, behält nur gut unterstützte."""
    clusters = []
    for c in cands:
        for cl in clusters:
            mx, my = np.mean(cl, axis=0)[:2]
            if np.hypot(c[0] - mx, c[1] - my) < dist:
                cl.append(c)
                break
        else:
            clusters.append([c])
    return [tuple(float(v) for v in np.mean(cl, axis=0)) for cl in clusters if len(cl) >= min_support]


def detect_arcs(gray, min_r, max_r, seg_len=50, step=30, max_fehler=1.5, dist=25, min_support=3):
    """Kreise aus Kantenbögen als Liste von (x, y, r)."""
    edges = cv.Canny(gray, *CANNY)
    contours, _ = cv.findContours(edges, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)
    cands = []
    for cnt in contours:
        for seg in split_contour(cnt.reshape(-1, 2), seg_len, step):
            cx, cy, r, fehler = fit_circle(seg)
            if min_r <= r <= max_r and fehler <= max_fehler:
                cands.append((cx, cy, r))
    return cluster_circles(cands, dist, min_support)


def edge_support(gray, circles, tol=3, n=180):
    """Pro Kreis der Anteil des Umfangs (0..1), der auf einer radial ausgerichteten Kante liegt."""
    edges = cv.Canny(gray, *CANNY) > 0
    gx, gy = cv.Sobel(gray, cv.CV_32F, 1, 0), cv.Sobel(gray, cv.CV_32F, 0, 1)
    H, W = gray.shape
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    cos, sin = np.cos(t), np.sin(t)
    dr = np.arange(-tol, tol + 1)[:, None]  # Kante darf um tol px neben dem Kreis liegen

    support = []
    for x, y, r in circles:
        px = np.round(x + (r + dr) * cos).astype(int)
        py = np.round(y + (r + dr) * sin).astype(int)
        inside = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        px, py = px.clip(0, W - 1), py.clip(0, H - 1)
        dx, dy = gx[py, px], gy[py, px]
        radial = np.abs(dx * cos + dy * sin) > 0.9 * np.hypot(dx, dy)
        support.append(float((inside & edges[py, px] & radial).any(axis=0).mean()))
    return support


def select_circles(circles, conf, min_conf, factor=0.8):
    """Verwirft schwach belegte Kreise und löst Überlappungen auf. Gibt (x, y, r, conf) zurück.

    Sortiert nach conf * r, damit der Außenrand gegen den inneren Ring der 1€/2€-Münzen gewinnt.
    """
    cands = [(*c, s) for c, s in zip(circles, conf) if s >= min_conf]
    final = []
    for x, y, r, s in sorted(cands, key=lambda c: -c[3] * c[2]):
        if all(np.hypot(x - x2, y - y2) >= factor * max(r, r2) for x2, y2, r2, _ in final):
            final.append((x, y, r, s))
    return final


def detect_coins(img, method="alt", min_r=35, max_r=135, min_conf=None, with_conf=False):
    """BGR-Bild -> Liste von Kreisen (x, y, r) in Pixeln des Originalbilds.

    with_conf=True liefert (x, y, r, conf).

    min_r und max_r gelten für die Arbeitsgröße WORK_SIZE.
    """
    if min_conf is None:
        min_conf = MIN_CONF[method]
    scale = WORK_SIZE / max(img.shape[:2])
    if scale != 1:
        img = cv.resize(img, None, fx=scale, fy=scale,
                        interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR)
    gray = to_gray(img)
    if method == "alt":
        circles = detect_hough_alt(gray, min_r, max_r)
    elif method == "hough_arcs":
        circles = detect_hough(gray, min_r, max_r) + detect_arcs(gray, min_r, max_r)
    else:
        raise ValueError(f"Unbekannte Methode: {method}")
    found = select_circles(circles, edge_support(gray, circles), min_conf)
    found = [(x / scale, y / scale, r / scale, s) for x, y, r, s in found]
    return found if with_conf else [c[:3] for c in found]


def to_yolo_lines(circles, width, height):
    """Kreise -> YOLO-Zeilen 'cls cx cy w h conf' (normiert, cls immer 0 = coin, w = h = 2r in Pixeln)."""
    return [f"0 {x / width:.6f} {y / height:.6f} {2 * r / width:.6f} {2 * r / height:.6f} {s:.4f}"
            for x, y, r, s in circles]


def draw_circles(img, circles):
    out = img.copy()
    for i, (x, y, r, _) in enumerate(circles):
        center = int(round(x)), int(round(y))
        cv.circle(out, center, int(round(r)), (0, 255, 0), 3)
        cv.putText(out, str(i), center, cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    return out
