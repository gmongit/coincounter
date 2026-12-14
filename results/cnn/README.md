# CNN-Ergebnisse

Kopien der Auswertungen aus `runs/cnn/<lauf>/` (dort gitignored). Die Modellgewichte (`best.pt`, 45 MB)
liegen bewusst **nicht** im Git.

Erzeugt mit `python -m scripts.train_cnn ...` und `python -m scripts.eval_cnn e3_resnet_all e5_resnet_all3`.
Die Klassifikation läuft auf Münz-Ausschnitten aus den **Label-Boxen** (perfekter Detektor angenommen).

| Lauf | Modell / Trainingsdaten | dataset2-val F1 | coins-test acc / F1 | euro_small-test acc / F1 | euro_small: exakte Fotos / MAE |
|---|---|---|---|---|---|
| `e3_resnet_all` | ResNet-18, dataset2 + coins | 1.000 | 0.862 / 0.830 | 0.480 / 0.464 | 30 % / 139 ct |
| `e5_resnet_all3` | ResNet-18, dataset2 + coins + euro_small | 1.000 | 0.888 / 0.841 | 0.892 / 0.888 | 66 % / 21 ct |

Pro Lauf:

- `config.json`: Trainingsparameter
- `history.json`, `curves.png`: Verlauf von Loss und Genauigkeit pro Epoche
- `results.json`: alle Kennzahlen inkl. Recall pro Klasse und Gesamtbetrag pro Foto
- `confusion_*.png`: Verwechslungsmatrizen pro Testset

`e5_resnet_all3` ist das aktuelle finale Modell.

AI decleration: Datenzusammenfassung, Grafiken, etc. von CLAUDE
