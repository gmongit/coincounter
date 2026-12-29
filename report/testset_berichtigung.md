# Berichtigung des Testsets am 29.12.2026

Modelle, Einstellungen und Auswertungscode sind unverändert. Korrigiert wurde nur nach dem, was auf den Fotos zu sehen ist, nicht nach den Vorhersagen.

## Geändert

| Was | Wo |
|---|---|
| Doppelte Fotos entfernt | `test_026`, `027`, `028` (Kopien von `022`, `023`, `024`) |
| 20c und 50c vertauscht | `test_017`, Zeilen 8 und 9 |
| 20c → 50c | `test_024`, Zeile 3 |
| 1c und 2c vertauscht | `test_036`, Zeilen 6 und 7 |
| 50c → 20c | `test_041`, Zeile 2 |
| `seite` → zahl | `test_002`, `003`, `004` |
| `seite` → kopf | `test_005`, `061` |

## Unsicher und deshalb nicht geändert

Die Münzen sind nicht mehr vorhanden. Im Bericht offengelegt.

| Foto | Label | Vermutung |
|---|---|---|
| `test_064`, Zeile 6 | 1c | sehr wahrscheinlich 2c |
| `test_067`, Zeile 1 | 20c | sehr wahrscheinlich 50c |
| `test_067`, Zeile 2 | 10c | sehr wahrscheinlich 20c |
| `test_067`, Zeilen 6 und 13 | 2c | vielleicht 5c, nicht zu klären |

Probe mit den drei wahrscheinlichen Korrekturen: B 35,9 statt 37,5 % exakt, B2 39,1 statt 40,6 %, Klasse höchstens rund 0,5 Punkte anders.

## Ergebnis

| System | exakt alt → neu | Klasse alt → neu | MAE alt → neu / ct | Bias alt → neu / ct |
|---|---|---|---|---|
| A | 13,4 → 14,1 % | 67,2 → 66,5 % | 52,9 → 52,3 | −10,6 → −14,7 |
| B | 35,8 → 37,5 % | 79,3 → 80,1 % | 76,4 → 75,0 | +65,1 → +63,2 |
| B2 | 38,8 → 40,6 % | 79,3 → 80,0 % | 48,8 → 46,5 | +33,6 → +30,5 |
| C | 9,0 → 9,4 % | 44,8 → 44,9 % | 75,2 → 76,1 | +34,1 → +33,1 |
| klassisch + CNN | 34,3 → 35,9 % | 81,5 → 82,8 % | 63,5 → 60,5 | +2,7 → −3,2 |

## Zurück zum alten Stand

- **Alter Bericht:** `main.tex`, `main.pdf`, `Sections/report.tex` und `Quellen.bib` sind unverändert.
- **Alte Ergebnisse:** `runs/eval/testset_final/` und `runs/eval/tree_test_B2/` sind unverändert.
- **Altes Testset:** Simon hat eine vollständige Sicherung. Zurückkopieren nach `datasets/testset`.

`datasets/` liegt nicht im Repo. Wer das Testset selbst hat, muss die Tabelle oben nachtragen.
