# Paketversionen: Bericht und Installation

Stand: 29.12.2026. Alle Versionen aus der installierten `.venv` gelesen und in `requirements.txt` festgeschrieben. **Keine Abweichung vom Bericht** (`Sections/report.tex`, Z. 83).

| Paket | Bericht | Installiert |
|---|---|---|
| Python | 3.13 | 3.13.16 |
| opencv-python | 5.1 | 5.1.0.95 |
| numpy | 2.5 | 2.5.5 |
| torch | 2.15 | 2.15.0 (CPU) |
| torchvision | 0.29 | 0.29.2 (CPU) |
| ultralytics | 8.4 | 8.4.216, auch im Checkpoint `coin_n/weights/best.pt` |
| matplotlib | nicht genannt | 3.11.2, auch in den Metadaten der Abbildungen |
| scikit-learn, pyyaml, tqdm, ipykernel, pytest | nicht genannt | 1.9.1, 6.0.3, 4.70.1, 7.4.0, 9.2.0 |

Der Zusatz `+cpu` steht nicht in `requirements.txt`, damit auch ein CUDA-Build passt.
