"""Optionale Korrektur der CNN-Klassen über die Münzgröße (Klassifikator "cnn_size", Standard: aus).

Das CNN sieht jede Münze einzeln und auf dieselbe Größe skaliert, kennt den Durchmesser also nicht.
Hier werden seine Wahrscheinlichkeiten mit dem gemeinsamen Größenmaßstab aus feature_classifier.add_size
kombiniert (ein Maßstab pro Foto, mit Ausgleich für schräge Fotos):

    Bewertung(Klasse) = CNN_WEIGHT * log(CNN-Wahrscheinlichkeit) + Größen-Log-Likelihood

Die Größe kann eine Klasse höchstens um MIN_SIZE_LOGLIK (-6) abwerten. Bei CNN_WEIGHT = 1 bleibt eine Klasse
deshalb immer stehen, wenn das CNN sie mehr als e^6 (rund 400) Mal so wahrscheinlich findet wie jede andere.

Grenzen: Bei nur einer Münze ändert sich nichts. Fremdmünzen, falsche Treffer und am Bildrand abgeschnittene
Münzen haben keinen passenden Durchmesser und können den Maßstab stören.
"""
import numpy as np

from coincounter.feature_classifier import add_size

# NICHT abgestimmt: 1 = CNN-Wahrscheinlichkeiten unverändert übernehmen. Kleiner = Größe zählt mehr.
# Nur auf dataset2 einstellen, nie auf dem Testset.
CNN_WEIGHT = 1.0
PROB_FLOOR = 1e-6  # verhindert log(0)


def rescore(probs, diameters, y, cnn_weight=CNN_WEIGHT):
    """Neue Wahrscheinlichkeiten (N, 8) aus CNN-Wahrscheinlichkeiten und Größe.

    probs: (N, 8) in der Reihenfolge von CLASS_NAMES, diameters in Pixeln,
    y = Höhe der Münzmitte im Bild, geteilt durch die längere Bildseite (wie in classify_coins).
    """
    probs = np.asarray(probs, dtype=float)
    if len(probs) < 2:  # kein Größenvergleich möglich
        return probs
    loglik = add_size(cnn_weight * np.log(np.maximum(probs, PROB_FLOOR)), diameters, y)
    return np.exp(loglik - np.logaddexp.reduce(loglik, axis=1, keepdims=True))
