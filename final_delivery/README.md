# Entrega final: reconocimiento y detección en xView

Contenido:

- **Informe único** de las dos competiciones (todas las fases): se compila en Overleaf desde `reports/overleaf_project.zip`, abriendo `delivery_final_report.tex` con pdfLaTeX.
- **Un notebook por fase** en `notebooks/`, cada uno con el código y los resultados del mejor modelo de esa fase.

Cada notebook declara en su celda de seguimiento el `EXP_ID` del experimento que implementa. Ese identificador remite a la bitácora (`LOGBOOK.md`) de su proyecto: `image-recognition` o `image-detection`.

## Correspondencia fase → notebook → modelo → nota

### Reconocimiento (13 clases, accuracy)

| Fase | Notebook | Modelo del notebook (`EXP_ID`) | Envío a Codabench | Accuracy en test |
|---|---|---|---|---|
| 1. Red densa | `recognition_phase1_ffnn.ipynb` | 4 capas de 256, entrada 16 px (EXP-010) | el del notebook | 53,23 % |
| 2. Regularización | `recognition_phase2_regularization.ipynb` | + BatchNorm y giros de 90° (EXP-021) | el del notebook | 55,26 % |
| 3. CNN desde cero | `recognition_phase3_cnn.ipynb` | CNN propia a 112 px + TTA (EXP-046) | ensemble de 12 CNN reentrenadas (EXP-051) | 81,65 % (el notebook solo: 78,65 %) |
| 4. Transfer learning | `recognition_phase4_transfer.ipynb` | 3 DINOv3-L con train + val (EXP-065) | el del notebook | 85,20 % |
| 5. Modelo final | `recognition_phase5_final.ipynb` | 3 DINOv3-L con la receta de EXP-067 + los 3 de la fase 4 (EXP-081_mix) | el del notebook | **86,64 %** |

### Detección (4 clases, mAP@50)

| Fase | Notebook | Modelo (`EXP_ID`) | mAP@50 val | mAP@50 Codabench |
|---|---|---|---|---|
| 1. Una etapa | `detection_phase1_one_stage.ipynb` | YOLO11s (EXP-002) | 0,495 | 0,448* |
| 2. Dos etapas | `detection_phase2_two_stage.ipynb` | Faster R-CNN, anclas 16 px, NMS 0,5 + TTA (EXP-010) | 0,539 | 0,484* |
| 3. Modelo final | `detection_phase3_final.ipynb` | Ensemble de 4 detectores con TTA (EXP-028) | 0,590 | **0,552** |

\* Los envíos de las fases 1 y 2 truncaban las coordenadas a enteros (ISS-010). Medido en validación, eso cuesta 0,63 pp de mAP@50. El envío final redondea.

## Cómo se ejecutan

- **Notebooks de fases 1 a 3 de reconocimiento y 1 a 2 de detección:** son los entregados en su momento, con sus salidas. Los de reconocimiento salen de las etiquetas `delivery-01`, `delivery-02` y `delivery-03` de su repositorio.
- **Notebooks nuevos** (fases 4 y 5 de reconocimiento y fase 3 de detección): cargan los pesos ya entrenados, muestran las métricas de validación de su receta y generan el `prediction.zip` del test. El código de entrenamiento está incluido pero desactivado (`TRAIN = False` / `RETRAIN = False`), porque reentrenar cuesta horas de GPU.
- **Dónde se ejecutaron:** los de las fases 1 y 2 de reconocimiento, en un portátil con una RTX 4050. Los demás, en el supercomputador Magerit (CeSViMa), con `tools/run_notebook.py` dentro de un trabajo de SLURM.
