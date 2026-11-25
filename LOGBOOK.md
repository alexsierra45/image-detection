# LOGBOOK: xview_detection

Detección de 4 clases (Small car, Bus, Truck, Building) en tiles 640×640 de imágenes de satélite de xView [R1].

Bitácora viva del proyecto: todo cambio, experimento, idea, incidencia y decisión, con su justificación teórica. Es la memoria del proyecto: si no está aquí, no pasó. Proceso heredado de `../image-recognition` (DEC-001).

**Convenciones**
- IDs: `EXP-###` experimento · `CHG-###` cambio de código sin efecto en el modelo · `ISS-###` incidencia · `IDEA-###` idea pendiente · `DEC-###` decisión.
- Citas: `[C#]` documentos del curso en [references/](references/README.md) (con página o sección), `[R#]` referencias externas (al final).
- Métricas crudas por run: [experiments/experiments.csv](experiments/experiments.csv) y `experiments/history/<run_id>.json`. Curvas: `experiments/runs/<run_id>/results.csv` (YOLO) o `history.csv` (torchvision). Detecciones de val: `experiments/preds/<run_id>_val.npz` (no versionado).
- **Métricas del challenge** (las del leaderboard y de la celda 19 del notebook del profesor): **mAP@50** (decide), Mean Accuracy, Mean Precision, Mean Recall, siempre sobre el split de validación fijo (DEC-002).
- Un experimento cambia **un solo factor** respecto a su experimento base, para poder atribuirle el efecto.
- Lo que no se ha ejecutado figura como *pendiente*; nunca se anotan resultados de memoria. Estados de un run: código escrito → enviado (id) → terminado → validado.

---

## Estado actual

| | |
|---|---|
| Etapa del curso | **Entrega 1: detectores de una etapa** (cierra el 2026-11-29 a las 23:00, DEC-004) |
| Entorno | Magerit: `.venv` con Python 3.13.5, torch 2.6.0+cu124, Ultralytics 8.4.218 (CHG-001). GPU *pendiente de verificar* (`slurm/gpu_check.sbatch`) |
| Datos | Split por escena fijo (DEC-002): train 6838 / val 768 tiles (55 escenas). Export a YOLO en `cache/yolo` (CHG-002): 481 105 cajas, 7 descartadas, 44 344 recortadas al borde |
| Métrica | Port 1:1 de la del profesor (CHG-003), validado: GT → mAP 1; versión rápida == referencia |
| Mejor experimento | EXP-002 (YOLO11s): mAP@50 49,52 % en val. +3,94 pp sobre EXP-001, IC 95 % [+2,69, +5,28] |
| Referencia | Notebook del profesor (KerasCV YOLOv8-xs, 40 épocas, split aleatorio por tile): mAP 19,73 %, mRecall 21,07 %, mPrecision 37,37 %, mAccuracy 33,92 %. No comparable con nuestro split |
| Próximo paso | Subir `submissions/EXP-002_c001/prediction.zip` (conf 0.01, DEC-006) a Codabench y anotar la nota como `cb-final` en `delivery.yaml` y en EXP-008; después, `make bundle D=01` sin errores y subir el zip a Overleaf |

## Índice de experimentos

| ID | Fecha | Fase | Cambio respecto a la base | Base | mAP@50 | mRecall | mPrecision | mAcc | Run | Estado |
|----|-------|------|---------------------------|------|--------|---------|------------|------|-----|--------|
| EXP-001 | 2026-11-24 | P1 | YOLO11n COCO, 640, presupuesto 2,1 h (baseline, CHG-010) | — | 45,58 | 59,41 | 6,66 | 7,26 | `EXP-001_yolo11n` | validado (1394533) |
| EXP-002 | 2026-11-24 | P1 | Talla s (178 ép. con presupuesto 2,1 h, ISS-006) | EXP-001 | 49,52 | 61,98 | 7,82 | 8,51 | `EXP-002_yolo11s` | validado (1394534) |
| EXP-003 | — | P1 | Talla m | EXP-001 | | | | | `EXP-003_yolo11m` | pendiente |
| EXP-004 | — | P2 | Desde cero (sin COCO) | EXP-001 | | | | | `EXP-004_yolo11n_scratch` | pendiente |
| EXP-005 | — | P3 | imgsz 1024 | mejor talla | | | | | `EXP-005_*_1024` | pendiente |
| EXP-006 | 2026-11-24 | P4 | SSD300-VGG16 COCO (torchvision) | — | 15,96 | 28,63 | 7,97 | 2,82 | `EXP-006_ssd300` | validado (1394535) |
| EXP-007 | 2026-11-24 | P4 | RetinaNet-R50-FPN v2 COCO (torchvision), 18 ép. | — | 31,90 | 54,79 | 2,61 | 3,12 | `EXP-007_retinanet` | validado (1394536) |
| EXP-008 | 2026-11-25 | P5 | Umbral de exportación 0.01 (DEC-006), sin reentrenar | EXP-002 | 49,30 | 60,13 | 13,73 | 15,60 | — | validado; 1.er envío (conf 0.001) Codabench 44,78 (2.º); envío final (conf 0.01) pendiente de subir |

---

## Experimentos

### EXP-002: YOLO11s (talla s)
- **Fecha:** 2026-11-24 · **Fase:** P1 · **Base:** EXP-001 · **Estado:** ejecutado y validado (trabajo 1394534, L40S r2n7, standard-gpu-centos, 1 h 23 min)
- **Hipótesis:** más capacidad que la n mejora la detección de objetos pequeños y de las clases raras (Bus, Truck).
- **Cambio:** `model=yolo11s`. **No es un solo factor:** `time: 2.1` (CHG-009) hizo que Ultralytics recalculara las épocas (ISS-006).
- **Fundamento:** escalado de profundidad y anchura de la familia YOLO11 [R5]: en COCO la s supera a la n en unos 7,5 pp de mAP50-95 (39,5 → 47,0, tabla de modelos de [R5]). Que eso se traslade a objetos pequeños de satélite es una hipótesis empírica.
- **Configuración:** la de EXP-001 con `model=yolo11s`, más `time: 2.1`. Optimizador elegido por Ultralytics: AdamW lr 0,00125.
- **Resultados** (run `EXP-002_yolo11s`, val de 768 tiles, conf 0.001, max_det 1500):
  - mAP@50 **49,52 %** · mRecall 61,98 % · mPrecision 7,82 % · mAcc 8,51 %.
  - AP por clase: Small car 75,45 · Bus 46,62 · Truck 13,52 · Building 62,50.
  - Entrenamiento: **178 épocas** (EarlyStopping, patience 100); mejor época 78; 28,1 s/época.
  - mAP50 interno de Ultralytics por época: 43,6 (ép. 10) · 51,3 (ép. 50) · **52,1 (ép. 78)** · 50,8 (ép. 120). Meseta desde la época 50; la val loss de clasificación toca fondo hacia la 78 y luego sube ligeramente (sobreajuste leve).
  - mPrecision y mAcc son bajas porque se exportan 498 850 detecciones con conf ≥ 0.001; es lo esperado y se ajusta en EXP-008.
  - Truck (13,5) es el cuello de botella: clase rara y confundible con Small car/Bus (IDEA-003).
- **Comparación:** frente a EXP-001 (mismo presupuesto de 2,1 h, CHG-010): **Δ mAP@50 +3,94 pp, IC 95 % [+2,69, +5,28] pp**, P(Δ ≤ 0) = 0,000 (bootstrap pareado por imagen, 500 réplicas, trabajo 1399467). Mejora significativa; mejora también en las otras tres métricas y en las cuatro clases.
- **Conclusión:** se confirma la hipótesis: la talla s es mejor que la n con un IC que excluye el 0. Es el mejor modelo de la entrega hasta ahora.
- **Siguiente paso:** EXP-008 (umbral de exportación) sobre este run.

### EXP-001: YOLO11n (baseline)
- **Fecha:** 2026-11-24 · **Fase:** P1 · **Base:** — · **Estado:** ejecutado y validado (trabajo 1394533, **A100-PCIE-40GB** r2n2, standard-gpu, 1 h 31 min; del 24/11 22:47 al 25/11 00:18)
- **Hipótesis:** YOLO11n preentrenado en COCO, con entrada nativa de 640 y `max_det` 1500, supera con holgura la referencia del profesor (mAP 19,7 % con YOLOv8-xs de KerasCV, otro split).
- **Cambio:** baseline.
- **Fundamento:** detector de una etapa sin anclas con FPN/PAN [R5, R7]; el preentrenamiento en COCO [R8] aporta rasgos de bajo nivel reutilizables.
- **Configuración:** `BASE` de `sweep.py` con presupuesto `time: 2.1` (CHG-010); AdamW lr 0,00125 (elegido por Ultralytics).
- **Resultados** (run `EXP-001_yolo11n`):
  - mAP@50 **45,58 %** · mRecall 59,41 % · mPrecision 6,66 % · mAcc 7,26 %.
  - AP: Small car 70,34 · Bus 40,60 · Truck 11,30 · Building 60,09.
  - **174 épocas** (EarlyStopping, patience 100); mejor época 74; 31,4 s/época en A100.
  - mAP50 interno de Ultralytics: 38,8 (ép. 10) · 45,5 (ép. 50) · **47,2 (ép. 74)** · 46,8 (ép. 174). Meseta desde la 50, igual que EXP-002.
- **Nota de comparabilidad:** EXP-001 corrió en A100 y EXP-002 en L40S. Los dos pararon por EarlyStopping (174 y 178 épocas), no por el tope de tiempo, así que el presupuesto no fue el factor limitante. Solo cambia el horizonte del calendario de lr (unas 240 frente a unas 270 épocas estimadas), un efecto de segundo orden.
- **Conclusión:** supera con mucho la referencia del profesor (aunque no es comparable directamente). Queda 3,9 pp por debajo de la talla s.

### EXP-007: RetinaNet-R50-FPN v2 (torchvision, COCO)
- **Fecha:** 2026-11-24 · **Fase:** P4 · **Base:** — (detector clásico de una etapa; con EXP-006 forma el bloque de torchvision) · **Estado:** ejecutado y validado (trabajo 1394536, L40S r2n7, standard-gpu-centos, 43 min)
- **Hipótesis:** la FPN (con un nivel P3 de stride 8 y anclas de 32 px) y la entrada de 800 px detectan objetos pequeños mucho mejor que SSD300. La focal loss compensa el desbalance fondo/objeto.
- **Cambio:** RetinaNet-R50-FPN v2 COCO, cabeza de clasificación para 4 clases; 18 épocas (CHG-009), batch 8, SGD lr 0,01 con warmup y coseno; entrada redimensionada a 800 (por defecto en torchvision).
- **Fundamento:** RetinaNet [R3, §4] = FPN [R7] + focal loss, que repondera los ejemplos fáciles de fondo.
- **Resultados** (run `EXP-007_retinanet`):
  - mAP@50 **31,90 %** · mRecall 54,79 % · mPrecision 2,61 % · mAcc 3,12 %.
  - AP: Small car 39,98 · Bus 25,37 · Truck 7,30 · Building 54,95.
  - 18/18 épocas (`max_hours` no actuó); mejor época 14; 143 s/época incluida la evaluación.
  - El mAP de val sube de forma sostenida (22,4 en la ép. 2 → 30,5 en la 10 → 31,9 en la 14) y se aplana al final del coseno. Val loss estable, sin sobreajuste.
- **Conclusión:** se confirma frente a SSD300 (+15,9 pp). Aun así, queda 13,7 pp por debajo de YOLO11n, sobre todo en Small car (40,0 frente a 70,3): las anclas mínimas de 32 px (unos 26 px en el tile original, por el reescalado ×1,25) siguen siendo grandes para coches de unos 15–20 px. Hipótesis no probada: anclas más pequeñas (`anchor_scales`) mejorarían Small car.

### EXP-008: umbral de confianza y `max_det` de exportación (sobre EXP-002)
- **Fecha:** 2026-11-25 · **Fase:** P5 · **Base:** EXP-002 · **Estado:** ejecutado y validado (trabajo 1399469, CPU en `debug`, 1 min 7 s)
- **Hipótesis:** el mAP@50 crece al exportar más detecciones (conf bajo, `max_det` alto), mientras que Mean Precision y Mean Accuracy, que cuentan cada detección exportada, caen. No hay un umbral que maximice las cuatro a la vez.
- **Cambio:** solo el filtro de exportación (`conf` de 0.001 a 0.5; `max_det` 300/1000/1500), sobre las detecciones de val guardadas; sin reentrenar.
- **Fundamento:** el AP VOC integra la curva PR entera [R6]; quitar detecciones de baja confianza solo puede recortar su cola de recall, así que el AP no sube al subir `conf`. Precisión, exactitud y recall con BACKGROUND (celda 19) se calculan sobre todas las detecciones exportadas, sin ordenarlas.
- **Resultados** (`experiments/infer/EXP-002_yolo11s_sweep.csv`), con `max_det` 1500:

  | conf | detecciones | mAP@50 | mAcc | mPrec | mRec |
  |---|---|---|---|---|---|
  | 0.001 | 498 850 | **49,52** | 8,51 | 7,82 | **61,98** |
  | 0.005 | 325 425 | 49,42 | 12,86 | 11,36 | 61,02 |
  | 0.01 | 264 938 | 49,30 | 15,60 | 13,73 | 60,13 |
  | 0.05 | 148 415 | 48,46 | 26,13 | 22,59 | 56,42 |
  | 0.1 | 106 211 | 47,14 | 33,91 | 28,79 | 52,41 |
  | 0.25 | 60 428 | 42,76 | 46,89 | 41,18 | 43,58 |
  | 0.3 | 52 825 | 40,65 | **48,50** | 44,06 | 40,34 |
  | 0.5 | 29 021 | 29,41 | 42,71 | **53,54** | 26,77 |

  - `max_det` 300 cuesta 2,7 pp de mAP@50 (46,85 con conf 0.001); 1000 frente a 1500 apenas cambia (−0,1 pp).
- **Conclusión:** se confirma la hipótesis. Como el leaderboard se decide por mAP@50, el máximo está en conf 0.001 y `max_det` 1500. Subir a 0.005–0.01 cuesta 0,1–0,2 pp de mAP@50 (dentro del ruido) y suma unos 4–7 pp a mAcc y mPrec. **Elección del usuario (2026-11-25): conf 0.001, `max_det` 1500** (máximo de mAP@50, la métrica que decide). Decidido solo con val (regla 8).
- **Submission** (trabajo 1399514, `debug-gpu`, A100 r2n2, 37 s; `predict.py EXP-002_yolo11s --conf 0.001`):
  - `submissions/EXP-002/prediction.zip` (13,9 MB, contiene solo `prediction.json`, 98 MB); configuración en `submission_info.json` (pesos `best.pt` de la época 78, iou 0.7, sin TTA).
  - Comprobado en el nodo de acceso: claves `images`/`annotations`/`categories` como en la celda 23; 852 imágenes, que coinciden exactamente con `xview_test/`; 589 678 detecciones (Building 440 899, Small car 125 493, Truck 19 501, Bus 3785); todos los `image_id` de las anotaciones existen; `bbox` int xyxy y `confidence` como cadena; conf mínima 0.001; máximo 1500 por imagen; la suma de `num_objects` cuadra con el total.
  - Nota: la celda 23 del profesor calcula `num_objects` como la suma de los cuadrados por clase (bug inocuo: el evaluador no lo usa); nosotros guardamos el recuento real.
- **Codabench (test, 2026-11-25; captura del leaderboard aportada por el usuario):** mAP@50 **44,78** · Mean Accuracy 8,86 · Mean Precision 6,97 · Mean Recall 59,70. **2.º puesto** por mAP@50.
  - Frente a val (49,52 / 8,51 / 7,82 / 61,98): −4,7 pp de mAP@50 en test (otras escenas; el val tiene solo 55 escenas). El patrón de las cuatro métricas es el mismo.
  - Los demás equipos visibles: 47,15 / 24,31 / 17,70 / 59,26 (1.º), 43,28 / 48,55 / 39,24 / 46,94 y 42,74 / 49,01 / 38,42 / 47,47. Su mAcc y su mPrec, mucho más altas, son coherentes con exportar con un umbral mayor: nuestro barrido de val da mAcc 46,9 y mPrec 41,2 con conf 0.25, y mAcc 26,1 y mPrec 22,6 con conf 0.05. La baja mAcc/mPrec propia es el compromiso elegido en EXP-008, no un fallo del formato.
  - El test no se usa para decidir (regla 8): la elección del umbral sigue basándose en val.
- **Envío final con conf 0.01 (DEC-006; trabajo 1399529, `debug-gpu`, A100 r2n2, `predict.py EXP-002_yolo11s --conf 0.01 --tag c001`):**
  - Salida: `submissions/EXP-002_c001/prediction.zip` (7,7 MB), 852 imágenes y 322 312 detecciones, conf mínima 0.01.
  - Comprobado: coincide exactamente con filtrar el primer envío a conf ≥ 0.01 (322 312 detecciones). Es lo esperado: el NMS solo suprime una caja con otra de mayor confianza.
  - Val con conf 0.01: mAP@50 49,30 · mRecall 60,13 · mPrecision 13,73 · mAcc 15,60.
  - Codabench: *pendiente* de que el usuario lo suba.

### EXP-006: SSD300-VGG16 (torchvision, COCO)
- **Fecha:** 2026-11-24 · **Fase:** P4 · **Base:** — (detector clásico de una etapa, referencia frente a YOLO) · **Estado:** ejecutado y validado (trabajo 1394535, L40S r2n7, standard-gpu-centos, 16 min)
- **Hipótesis:** SSD con su entrada original de 300 px rinde mal en objetos pequeños: el tile 640 se reduce a 300 y una caja mediana de unos 23 px queda en unos 11 px.
- **Cambio:** detector SSD300-VGG16 preentrenado en COCO, cabeza de clasificación para 4+1 clases; 24 épocas, batch 32, SGD lr 0,01 con warmup y coseno.
- **Fundamento:** SSD [R2, §2.1] predice desde mapas de varias escalas. Su mapa más fino (38×38 en la entrada 300) usa anclas de escala 0,07 × 300 ≈ 21 px (torchvision, `ssd300_vgg16`), unos 45 px en el tile original: mayores que la mayoría de los objetos de xView (mediana de unos 23 px).
- **Resultados** (run `EXP-006_ssd300`):
  - mAP@50 **15,96 %** · mRecall 28,63 % · mPrecision 7,97 % · mAcc 2,82 %.
  - AP: Small car 15,55 · Bus 0,17 · Truck 0,27 · Building 47,83.
  - 24/24 épocas (`max_hours` no actuó); mejor época 20; 39 s/época incluida la evaluación.
  - El mAP de val se estanca desde la época 12 (15,3 → 15,9) aunque la train loss sigue bajando: limita la resolución, no las épocas.
  - Todas las imágenes llegan al tope de 1500 detecciones (1 152 000 = 768 × 1500).
- **Conclusión:** se confirma la hipótesis. Solo Building, la clase de objetos grandes, se detecta razonablemente. SSD con entrada 300 no sirve para objetos de unos 20 px.
- **Siguiente paso:** opcional, SSD con entrada 640 (`min_size`), si sobra cola.

---

## Registro de cambios (CHG)

### CHG-001: entorno del proyecto en Magerit e infraestructura copiada de image-recognition (2026-11-24)
- **venv:** módulo `Python/3.13.5-GCCcore-14.3.0` (lleva RPATH: el venv arranca sin el módulo y sirve de kernel de VS Code) + `requirements.txt` fijado:
  - torch 2.6.0+cu124 y torchvision 0.21.0+cu124 (ISS-002);
  - Ultralytics 8.4.218, rasterio 1.4.4, scikit-learn 1.7.2, matplotlib 3.10.9, pandas 2.3.3.
  - Instalado con `TMPDIR` en SCRATCH y `pip cache purge` (lecciones de ISS-015 de recognition).
- **SLURM:**
  - `slurm/run.sbatch`: lanzador genérico; standard-gpu, 1 L40S, 12 CPU × 4 GB, 3 h.
  - `slurm/gpu_check.sbatch` + `tools/gpu_check.py`: torch ve la GPU, conv y NMS en GPU, `cv2.imread` == rasterio en 20 tif.
  - `slurm/env.sh`: `YOLO_CONFIG_DIR`, `TORCH_HOME` en `cache/`, `YOLO_OFFLINE=1`.
- **Pesos offline:** `tools/fetch_weights.py`, que solo descarga y se ejecuta en el nodo de acceso. Motivo: no consta que los nodos de cómputo tengan salida a internet.
- **Copiado de recognition:** `.claude/` (hooks, skills `log-experiment` y `next-ideas`, comando `/new-delivery`), `.githooks/pre-commit`, `tools/{setup.sh,run_notebook.py,nb_textconv.py}`, `plot_theme.py`, `.gitattributes`.
- **Enlaces simbólicos:** `xview_detection` → PROJECT (solo lectura) y `cache` → `SCRATCH/y404034/image-detection-cache` (permisos 700).

### CHG-002: módulo de datos `xview_det.py` (2026-11-24)
- **Anotaciones:** carga en O(N), agrupadas por imagen. El notebook del profesor recorre todas las anotaciones para cada imagen, en O(N·M).
- **Split:** fijo, agrupado por escena (DEC-002).
- **Export a Ultralytics** en `cache/yolo/`:
  - Las imágenes son symlinks a los tif de PROJECT, sin copia y sin gastar cuota.
  - Labels `cls xc yc w h` normalizados.
  - **Cajas recortadas al tile** y descartadas si quedan con < 1 px de ancho o alto (ISS-003). Este recorte solo afecta a los targets de entrenamiento: la evaluación usa siempre el GT crudo, como Codabench.
- **Formato del challenge:** `to_submission`, idéntico a la celda 23 del profesor. Escribe las detecciones ordenadas por clase y por confianza descendente (ISS-001).
- **Detecciones crudas en npz:** `save_dets` / `load_dets`, para reevaluar sin GPU.
- **Ejecutado (2026-11-24, `python xview_det.py`, 11 s de CPU):**
  - Split: train 6838 / val 768 tiles; 55 de 581 escenas en val. Desviación máxima de las proporciones respecto al 10 %: 0,46 pp.
  - Cajas en val: Small car 18 611, Bus 598, Truck 1085, Building 26 655.
  - Export (`cache/yolo/export_stats.json`): de 481 112 cajas se escriben 481 105; 7 se descartan por degeneradas y 44 344 se recortan al borde. Test: 852 symlinks.

### CHG-003: métrica del challenge, `det_metrics.py` (2026-11-24)
- `reference_evaluate`: port literal de las celdas 16-19 del profesor.
- `match` + `metrics`: la misma lógica vectorizada por imagen, con un registro por detección. Permite filtrar por `conf` y `max_det` sin volver a casar, y hacer bootstrap pareado por imagen (`bootstrap_delta`).
- Reglas de la referencia que se conservan:
  - IoU con la convención +1 px de VOC [R6].
  - TP solo si el GT de máxima IoU sigue libre.
  - AP con interpolación en todos los puntos.
  - Las tres métricas macro incluyen BACKGROUND en el promedio.
- Autotest (`python det_metrics.py`):
  - GT como predicción → mAP = 1;
  - predicciones ruidosas → la versión rápida coincide con la referencia hasta 1e-9.
- **Validado (2026-11-24)**, en el nodo de acceso (9 s de CPU):
  - GT como predicción: las 4 métricas valen 1,0000.
  - Con 60 imágenes de val y predicciones ruidosas, las dos versiones dan lo mismo en las 4 métricas: mAP50 0,158615, mAcc 0,295741, mPrec 0,222019, mRec 0,350021.

### CHG-004: `train_det.py`, `sweep.py` y `predict.py` (2026-11-24)
Flujo de un run:
1. Entrenar.
2. Predecir val con la configuración `infer` del run.
3. Calcular las métricas del challenge.
4. Escribir `history/<run_id>.json`, `preds/<run_id>_val.npz` y una fila de `experiments.csv`. La escritura del CSV va con lock, porque varios trabajos pueden terminar a la vez (ISS-016 de recognition).

Otros detalles:
- `sweep.py <nombre>`: un trabajo de SLURM por experimento. Se salta los runs ya registrados.
- `predict.py <run_id>` genera `submissions/<EXP>/prediction.{json,zip}` y comprueba el esquema.
- **Smoke YOLO validado (2026-11-24, trabajo 1394523, debug-gpu, A100, r2n3, 1:47):** `SMOKE_yolo11n` (5 % de train = 342 tiles, 2 épocas, 4 workers, sin caché).
  - 18 s por época, validación de 768 tiles incluida. Postproceso de 19,8 ms por imagen, sin avisos de `NMS time limit`.
  - Ultralytics encuentra las labels de los symlinks (`labels/train.cache` creado). AMP check superado sin conexión.
  - Val con la métrica del curso: mAP@50 0,085 (Ultralytics: 0,096). La diferencia viene del GT sin recortar, la IoU +1 px y la interpolación.
  - `n_det` = 768 × 1500: con `conf` 0,001, **todas las imágenes llegan al tope de `max_det`** (IDEA-001 / EXP-008).
  - Se quita `half=True` de `predict_yolo`: en Ultralytics 8.4 está deprecado y emitía un aviso por lote.
- **Smoke torchvision validado (trabajo 1394524, A100, 42 s):** `SMOKE_retinanet` (5 %, 1 época, batch 4) entrena a unas 38 img/s. Pérdidas de train y val, mAP@50 de val y `best.pt` funcionan; mAP@50 de val 0,039.
- El driver de r2n3 es ahora el **615.71.10** (el 2026-10-23 era el 545).

### CHG-005: detectores de torchvision, `tv_detectors.py` (2026-11-24)
- Modelos: SSD300-VGG16, SSDlite320 y RetinaNet-R50-FPN v2 con pesos COCO. Se sustituye la cabeza de clasificación por 4 + 1 clases (torchvision reserva la etiqueta 0 para el fondo).
- Entrenamiento: SGD con momentum, warmup lineal y coseno, AMP y clip de gradiente a 10. Aumentos: volteos horizontal y vertical.
- En cada época se calcula la pérdida de val (en modo train, sin gradiente y con el momentum de BN a 0). Cada `eval_every` épocas se calcula el mAP@50 de val, que elige `best.pt`.
- La inferencia usa `score_thresh = conf`, `detections_per_img = max_det` y `topk_candidates` alto: las imágenes tienen hasta 1029 objetos.
- **Bug corregido antes de encolar:** `retrieve_out_channels` está en `torchvision.models.detection._utils`, no en `ssd._utils`. Se encontró con una prueba en CPU en el nodo de acceso (construcción + un paso de train y eval con 1 imagen): SSD300 da pérdidas finitas y 1500 cajas en eval.

### CHG-007: herramientas de análisis sin GPU (2026-11-24)
- `tools/compare.py <base> <new>`: las 4 métricas de los dos runs y un bootstrap pareado por imagen de val del Δ mAP@50 (500 réplicas, IC 95 %). Guarda el resultado en `experiments/compare/`.
- `tools/infer_sweep.py <run>`: las 4 métricas en función del `conf` de exportación (0,001…0,5) y de `max_det` (300/1000/1500), a partir de `preds/<run>_val.npz`, sin volver a casar las detecciones (EXP-008, IDEA-001).
- `slurm/env.sh` añade `OPENCV_LOG_LEVEL=ERROR`: OpenCV emite 5 avisos por cada tif por las etiquetas GeoTIFF que no reconoce.

### CHG-008: notebook entregable, `plot_utils.py` y pipeline del informe adaptado a detección (2026-11-24)
- **`plot_utils.py`:** gráficas comunes al notebook y al informe:
  - pérdidas de train y val por época;
  - mAP@50 por época;
  - curvas PR por clase con la métrica del challenge;
  - matriz de confusión con BACKGROUND (como la celda 20 del profesor);
  - barras de las 4 métricas y AP por clase;
  - métricas frente al umbral de exportación;
  - tiles con GT y detecciones;
  - distribución de cajas por clase y por tamaño.
- **`input_size(cfg)`:** devuelve la entrada real de la red. torchvision reescala dentro del modelo: SSD300 a 300, RetinaNet a 800 de lado mínimo. `train_det.py` guarda ese valor en la columna `imgsz`; antes ponía 640 para todos.
  - Cambio comprobado antes de que arranquen los trabajos encolados, que leen el código al empezar: `import sweep, train_det, tv_detectors` correcto y configuraciones de EXP-001/002/006/007 idénticas.
- **`xview_detection.ipynb` (DEC-005 de la plantilla):** es la plantilla del profesor reescrita con estas partes:
  - cabecera con los alumnos;
  - celda de tracking con `EXP_ID`, `SWEEP_NAME` y `EXPORT_CONF`;
  - datos y split;
  - entrenamiento, o reutilización del run si ya existe (`RETRAIN = False`);
  - curvas;
  - validación con las salidas del profesor (Recall/Precision/AP por clase, mAccuracy, mRecall, mPrecision, mAP), matriz de confusión, PR y ejemplos;
  - test → `prediction.json` + `prediction.zip`.
  - `EXP_ID = 'EXP-002'` es provisional, hasta elegir el modelo final.
  - *Pendiente de ejecutar*, dentro de un trabajo de SLURM.
  - ISS-005: se intentó probar en el nodo de acceso, lo que va contra la regla del proyecto; el usuario lo interrumpió.
- **Pipeline del informe:**
  - Se copian de recognition sin cambios `scripts/{project_paths,plot_style,draft_sections,pack_bundle,check_bundle}.py`, `reports/template/`, `reports/overleaf/common/` y `Makefile`.
  - **`scripts/build_results.py` se reescribe para detección:**
    - macros del dataset (`data-*`);
    - macros por modelo (`<key>-map50`, `-mean-rec`, `-ap-truck`, `-imgsz`, `-epochs`…);
    - deltas, comparaciones con IC (`experiments/compare/`), umbrales (`experiments/infer/`) y notas de Codabench;
    - tablas `models` y `class_ap`.
  - **`scripts/build_figures.py` se reescribe con 9 tipos de figura** sobre `plot_utils`. Una figura cuyos runs faltan sale como marcador, para poder montar el paquete antes de tener todos los resultados.
  - **`reports/delivery_01/`:** `delivery.yaml`, `figure_specs.yaml` y borradores de las 13 secciones.
    - Datos, protocolo, modelos, referencias y feedback de Cesvima ya están redactados.
    - Las decisiones y conclusiones quedan como `\todoslot` hasta tener resultados.
  - **Probado con los runs SMOKE** (entrega de prueba, ya borrada): 78 macros, 2 tablas y 10 figuras.
    - `build_figures` tardaba 332 s de CPU porque repetía el emparejamiento por figura. Ahora lo cachea por run.
  - **`make bundle D=01`** genera el paquete. `check_bundle` solo deja errores esperados: `\todoslot` y macros o tablas de runs pendientes. Figuras en el mismo orden en informe y slides.
  - Aviso abierto: 11 frames y 11 min de notas (objetivo: 8–10 frames y ~10 min).
- **`tools/infer_sweep.py` probado con `SMOKE_yolo11n`:** 160 s de CPU en el nodo de acceso, dentro del límite.

### CHG-009: `--time` recortado y topes de tiempo dentro del entrenamiento (2026-11-24)
Por ISS-004 y con autorización del usuario, se bajó con `scontrol update` el `--time` de los tres trabajos que, según la estimación de las 15:10, arrancaban después del cierre:

| Trabajo | Experimento | `--time` | Tope de tiempo dentro del entrenamiento |
|---|---|---|---|
| 1394534 | EXP-002 | 3:30 → 2:30 | `time: 2.1` h de Ultralytics |
| 1394535 | EXP-006 | 2:00 → 1:30 | `max_hours: 1.4` |
| 1394536 | EXP-007 | 3:00 → 2:15 | `max_hours: 1.9`; épocas 24 → 18 |

- **Por qué hace falta el tope:** si SLURM mata el trabajo al agotar el `--time`, el run no llega a predecir val ni a registrarse.
- **En Ultralytics,** `time` ajusta el entrenamiento a ese número de horas. Solo actúa si la GPU es lenta, y las épocas que se llegan a hacer quedan en `actual_epochs`.
- **En torchvision (`tv_args.max_hours`):** antes de cada época se comprueba si otra más cabría en el tope. Si no cabe, se evalúa esa época y se para.
- **Efecto sobre las comparaciones:** EXP-007 pasa a 18 épocas. Su comparación con EXP-006 (24 épocas) se lee como «con presupuesto similar», no como igualdad de épocas.
- **Comprobado** en el nodo de acceso: imports correctos y configuraciones de EXP-001/002/006/007 como se esperaba.
- **Partición sin explotar:** la asociación de la cuenta incluye `standard-gpu-centos` (`r2n[1-2,7-9]`, con A100 en r2n1 y L40S en r2n7). Las notas globales del 2026-10-23 no la recogían. Su arranque estimado era el 26/11 12:45 (A100) o el 27/11 14:00 (L40S).
  - **El venv funciona en CentOS** (gpu_check, trabajo 1394859, `debug-gpu-centos`, A100 en r2n1, 2 CPU, 5 min; COMPLETED en 20 s): torch con cu124, AMP, NMS en GPU, cv2 == rasterio y Ultralytics, todo correcto. El aviso `sticky modules could not be reloaded: apps` es inofensivo, porque el venv lleva RPATH. En `debug-gpu-centos`, la QoS rechaza la forma de 4 CPU y 10 min (`QOSMaxCpuMinutesPerJobLimit`).
  - **Las dos particiones a la vez no se pueden pedir:** `scontrol update Partition=standard-gpu,standard-gpu-centos` falla con «Multiple partition job request not supported when a partition is set in the association».
  - **Cambio aplicado (con autorización del usuario):** EXP-002, EXP-006 y EXP-007 (1394534/5/6) pasan a `standard-gpu-centos`. EXP-001 se queda en `standard-gpu`, donde ya llegaba a tiempo (26/11 19:32).
  - **Nuevas estimaciones (2026-11-24, 15:18):**

    | Trabajo | Experimento | Partición | Arranque estimado |
    |---|---|---|---|
    | 1394534 | EXP-002 | standard-gpu-centos | 25/11 12:45 |
    | 1394535 | EXP-006 | standard-gpu-centos | 25/11 15:16 |
    | 1394536 | EXP-007 | standard-gpu-centos | 25/11 16:46 |
    | 1394533 | EXP-001 | standard-gpu | 26/11 19:32 |

    Antes se estimaban para el 30/11. Para EXP-001 en CentOS, `--test-only` da el 26/11 14:00. Se deja en `standard-gpu` para no depender de una sola partición.

### CHG-010: presupuesto de tiempo común de 2,1 h para todos los YOLO (2026-11-24)
- **Por qué:** ISS-006. EXP-002 entrenó con `time: 2.1`, que en Ultralytics sustituye a `epochs`. Por decisión del usuario (opción 1), los demás YOLO usan la misma regla para que EXP-001 y EXP-002 solo difieran en la talla.
- **Cambio en `sweep.py`:**
  - `BASE` incluye `yolo_args={'time': 2.1}`. Afecta a EXP-001 (en cola, 1394533; `sweep.py` se lee al arrancar), EXP-003, EXP-004 y EXP-005.
  - `exp002` queda igual que como se ejecutó (hereda el `time` de `BASE`).
  - El smoke pone `time: None` para seguir en 2 épocas.
  - Los modelos de torchvision no usan `yolo_args`: no les afecta.
- **Protocolo resultante:** las tallas se comparan a igual presupuesto de tiempo de entrenamiento (2,1 h en L40S, con EarlyStopping de patience 100), no a igual número de épocas. `epochs=50` del CSV ya no es el número real; el real está en `actual_epochs`.
- **Recursos:** EXP-001 tiene `--time 3:00`, suficiente para 2,1 h de entrenamiento más la predicción de val.
- **Comprobado** en el nodo de acceso (solo imports): smoke `time=None`; exp001/002/003/004 y EXP-005 con `time=2.1`.

### CHG-011: `slurm/cpu.sbatch` para análisis sin GPU (2026-11-25)
- **Qué:** plantilla para `tools/compare.py` e `tools/infer_sweep.py`: partición `debug`, 2 CPU × 8 GB, 30 min, sin GPU.
- **Por qué:**
  - Estos análisis (emparejamiento de unas 500k detecciones y bootstrap) superan lo razonable para el nodo de acceso: el barrido sobre SMOKE ya gastó 160 s de CPU.
  - En `standard`, `--test-only` estimaba el arranque el 01/12, después del cierre; en `debug`, inmediato.
  - Son trabajos cortos por naturaleza (< 30 min), dentro del uso previsto de `debug`, no un troceado para eludir límites.
- **Estado:** enviados con autorización (25/11): 1399467 (`compare` EXP-001 vs EXP-002; COMPLETED en 14 min 29 s), 1399468 (`compare` EXP-006 vs EXP-007; **TIMEOUT** a los 30 min, ISS-007) y 1399469 (`infer_sweep` EXP-002, EXP-008; COMPLETED en 1 min 7 s).

### CHG-012: informe y slides de la entrega 1 redactados con los resultados (2026-11-25)
- **`delivery.yaml`:**
  - `final_experiment: EXP-002` y `models.final`.
  - Deltas: nuevo `gain-retinanet-ssd`.
  - Fuera `cmp-retinanet`: no hay bootstrap, ISS-007.
  - `infer_sweeps` de EXP-008: conf 0.001 (envío), 0.01, 0.05, 0.25, 0.3, 0.5 y `max_det` 300.
- **`figure_specs.yaml`:** `conf_sweep`, `pr_curves`, `examples` y `confusion` apuntan a `final`.
- **Borradores:** todos los `\todoslot` rellenados, con cifras solo vía `\res{}`, salvo la nota de Codabench (pendiente del envío). También:
  - recursos usados (Cesvima, GPU de cada run desde `experiments.csv`);
  - presupuesto real de YOLO (CHG-010);
  - corregida la escala de las cajas por defecto de SSD (7 % de la entrada, no 10 %);
  - lectura de las curvas, PR, ejemplos y matriz de confusión (conf ≥ 0,25), revisadas como imagen.
- **Corrección:** el IC de EXP-002 frente a EXP-001 se había transcrito mal en esta bitácora (+4,98); el valor de `experiments/compare/` es **[+2,69, +5,28] pp**.
- **Actualización (2026-11-25, noche):**
  - Primer envío registrado como `cb-first`.
  - Umbral final 0.01 (DEC-006).
  - Recorte por extensión: fuera la figura y la diapositiva de ejemplos, y texto del umbral condensado.
  - Resultado: informe de unas 6,4 páginas (estimación) y 10 diapositivas; 4 errores, todos por la nota de Codabench del envío final (`cb-final`).
- **Notebook entregable ejecutado** (trabajo 1399530, `debug-gpu`, A100 r2n2, 1 min 22 s, `tools/run_notebook.py`), con `EXP_ID='EXP-002'`, `EXPORT_CONF=0.01` y `RETRAIN=False` (reutiliza `best.pt` y la historia):
  - Val: mAP 49,298 %, mAcc 15,599 %, mRec 60,126 %, mPrec 13,727 %, 264 938 detecciones; coincide con el barrido de EXP-008.
  - Test: 852 imágenes y 322 312 detecciones, igual que `submissions/EXP-002_c001/`.
  - Salidas guardadas en el propio notebook; `prediction.{json,zip}` en la raíz (sin versionar).
- **Antes (primera versión), `make bundle D=01`:** 6 errores, todos por la nota de Codabench (`cb-final-*`). Dos avisos:
  - informe de unas 6,7 páginas, sobre el rango de 4–6;
  - 11 diapositivas de contenido, sobre las 8–10 esperadas.

---

## Incidencias (ISS)

### ISS-001: el evaluador del profesor desalinea confianzas y cajas si las predicciones no vienen ordenadas · mitigada (→ CHG-002)
En la celda 18, `pred_boxes` se reordena por confianza descendente, pero la confianza que se guarda es `pred_confidences[pred_idx]`, que es el índice de la lista **sin** ordenar. Si las detecciones de una imagen y clase no llegan ya ordenadas, cada TP/FP queda asociado a la confianza de otra caja, la curva PR se desordena y el AP baja.

Probablemente Codabench usa el mismo código. Por eso `to_submission` escribe siempre las detecciones ordenadas por confianza descendente dentro de cada clase; así el `argsort` es la identidad y no hay desalineación. `det_metrics.reference_evaluate` conserva el bug a propósito.

### ISS-002: no hay torchvision cu121 para Python 3.13 · resuelta (→ CHG-001)
- El primer intento de instalar `torch==2.5.1+cu121` + `torchvision==0.20.1+cu121` falló: el índice cu121 no tiene torchvision 0.20.1 para cp313.
- Se pasa a torch 2.6.0+cu124 y torchvision 0.21.0+cu124.
- El driver de los nodos (545, CUDA 12.3) ejecuta el runtime 12.4 por compatibilidad entre versiones menores de CUDA 12, igual que TF 2.21 con CUDA 12.5/12.9 en recognition (CHG-029).
- **Confirmado (2026-11-24, trabajo 1394522, A100-PCIE-40GB, r2n3):** `cuda.is_available`, runtime 12.4, cuDNN 9.1, conv 3×3 (20× 16×3×640×640) en 0,40 s, autocast fp16 y NMS de torchvision en GPU, todo correcto.
  - El trabajo terminó en FAILED por un bug de rutas en la comprobación de imágenes de `tools/gpu_check.py` (anteponía `xview_detection/` dos veces). Ya está corregido.
  - Esa comprobación (solo lectura de 20 tif, sin GPU) se repitió en el nodo de acceso: `cv2.imread` == rasterio (con RGB↔BGR), 640×640×3 uint8.

### ISS-003: cajas de GT fuera del tile y degeneradas · abierta (mitigada en el entrenamiento)
- Unas 25 000 cajas se salen del tile 640×640 (x1 hasta −741, x2 hasta 1676) y 5 tienen ancho ≤ 0.
- Para entrenar se recortan (CHG-002).
- Para evaluar se usa el GT crudo, como hará Codabench. Consecuencia: una detección perfecta de la parte visible de un objeto cortado por el borde puede tener IoU < 0,5 con su GT y contar como FP + FN. Es un techo del mAP que afecta a todos los modelos por igual.

### ISS-004: standard-gpu saturada a 5 días de la entrega · abierta
- **Síntoma (2026-11-24, 13:45):** `sbatch --test-only` estima el arranque en standard-gpu para el **2026-12-05/06**, sea cual sea la forma del trabajo (1 GPU de cualquier tipo, 4 u 8 CPU, de 30 min a 3 h). La entrega es el 29/11.
- **Contexto:**
  - standard-gpu y debug-gpu comparten los mismos 5 nodos (`r2n[3-4,6,10-11]`, 392 CPU).
  - debug-gpu arranca enseguida, pero la QoS `debug` limita los minutos de GPU por trabajo: con `--time=01:00:00` salta `QOSMaxGRESMinutesPerJob`, así que el máximo real son unos 20 min.
  - No hay reservas (`scontrol show reservation`).
  - No vemos los trabajos de otros usuarios, así que no se puede saber la longitud real de la cola.
- **Lectura:** la estimación de `--test-only` es el peor caso, porque supone que todos los trabajos agotan su `--time`. El arranque real puede llegar antes.
- **Mitigación (decisión del usuario):** encolar ya lo esencial con presupuestos reducidos (DEC-005). Encadenar trabajos de debug para entrenar queda descartado: sería eludir el límite de la QoS.
- **Seguimiento (2026-11-24, 15:10):** los cuatro trabajos siguen en `PD (Priority)`. Arranque estimado:

  | Trabajo | Experimento | Arranque estimado | ¿Antes del cierre (29/11 23:00)? |
  |---|---|---|---|
  | 1394533 | EXP-001 | 26/11 19:32 | sí |
  | 1394534 | EXP-002 | 30/11 00:19 | no |
  | 1394535 | EXP-006 | 30/11 03:18 | no |
  | 1394536 | EXP-007 | 30/11 03:49 | no |

  A las 13:50 se estimaban el 28/11 y el 29/11 de madrugada.
- **Feedback para el informe:** es el principal problema de usar Cesvima en esta entrega.

### ISS-005: prueba del notebook lanzada en el nodo de acceso · resuelta
- **Qué pasó:** para validar `xview_detection.ipynb` se ejecutó con `tools/run_notebook.py` en el nodo de acceso una copia apuntada al run SMOKE, sin entrenamiento ni celdas de GPU.
- **Por qué es un problema:** va contra la regla del proyecto, que pide ejecutar los notebooks solo dentro de SLURM. El usuario lo interrumpió.
- **Limpieza:** se borró la copia `nb_smoke_test.ipynb`; no quedan procesos.
- **Regla en adelante:** el notebook solo se valida en un trabajo de SLURM, con autorización.

### ISS-006: el tope `time` de Ultralytics cambia el número de épocas de EXP-002 · resuelta (→ CHG-010)
- **Qué pasó:** CHG-009 añadió `time: 2.1` a EXP-002 pensando que solo cortaría el entrenamiento si la GPU era lenta. En Ultralytics 8.4, `time` **sustituye** a `epochs`: tras la primera época recalcula `epochs = ceil(time·3600 / s_por_época)` (`ultralytics/engine/trainer.py`, línea 695), unas 270 épocas en la L40S. El entrenamiento paró por EarlyStopping (patience 100) en la época 178, con la mejor en la 78.
- **Consecuencia:** EXP-002 difiere de EXP-001 (50 épocas) en talla **y** en épocas y calendario de lr (el lr lineal decae sobre unas 270 épocas, no sobre 50). La comparación de talla deja de ser de un solo factor.
- **Magnitud estimada** (mAP50 interno de Ultralytics, `results.csv`): 51,3 en la época 50 frente a 52,1 en la 78. Menos de 1 pp, pero con otro calendario de lr que a 50 épocas habría terminado decayendo.
- **Error de lectura:** la documentación de CHG-009 era incorrecta («solo actúa si la GPU es lenta»).
- **Opciones** (EXP-001 aún no ha arrancado, y `sweep.py` se lee al ejecutarse):
  1. Dar a EXP-001 también `time: 2.1` → misma regla de parada; el factor pasa a ser «talla con igual presupuesto de tiempo».
  2. Dejar EXP-001 en 50 épocas y reentrenar EXP-002 sin `time` (otra hora de GPU y otra cola).
  3. Dejarlo así y declarar la comparación confundida en el informe.
- **Decisión del usuario (2026-11-24):** opción 1, aplicada en CHG-010.

### ISS-007: `compare.py` SSD300 vs RetinaNet no cabe en 30 min · abierta
- **Qué pasó:** el trabajo 1399468 agotó su `--time` de 30 min sin escribir resultado.
- **Por qué:** cada uno de esos runs exporta unas 1,15 M detecciones (SSD llega al tope de 1500 en todas las imágenes), más del doble que YOLO (unas 0,5 M). El bootstrap (500 réplicas) recalcula la curva PR sobre todas ellas; con YOLO ya tardó 14,5 min.
- **Opciones:** repetir con `--time 0:59` (máximo de `debug`), con `--n-boot 200` o con `--conf 0.01` (recorta la cola de baja confianza, con efecto mínimo en el AP, según EXP-008). La diferencia (+15,9 pp) es tan grande que el IC no cambiará la conclusión.

---

## Ideas pendientes (backlog)

### IDEA-001: umbral de confianza de exportación · prioridad alta
- **Qué:** barrer `conf` (0,001…0,5) sobre las detecciones de val guardadas, sin reentrenar, y elegir el del envío (EXP-008).
- **Por qué:** el mAP@50 premia exportar muchas detecciones de baja confianza, porque solo añaden cola a la curva PR [R6]. Mean Precision y Mean Accuracy, en cambio, cuentan todas las exportadas como FP o TP, así que bajan.
- **Coste:** segundos (filtrado de `Records`).
- **Éxito:** un `conf` que mantenga el mAP@50 a < 0,2 pp del máximo y mejore las otras tres.

### IDEA-002: mayor resolución de entrada · prioridad alta (→ EXP-005)
- **Qué:** reescalar los tiles a 1024.
- **Por qué:** la mediana de los objetos es de unos 24×22 px. Con stride 8 en P3, un coche ocupa unas 3×3 celdas. Reescalar mejora la detección de objetos pequeños [R3, R7].
- **Coste:** unas 2,5 veces más por época.

### IDEA-003: desbalance Bus/Truck · prioridad media
- **Qué:** sobremuestrear los tiles que contienen Bus o Truck, o ponderar la pérdida de clase.
- **Por qué:** Building tiene 276k cajas y Bus 6,3k; el AP de Truck en el ejemplo del profesor es 0,36 %. La focal loss [R3] ya mitiga el desbalance fondo/objeto, pero no el desbalance entre clases.

---

## Decisiones (DEC)

### DEC-001: Ultralytics (YOLO) + torchvision (SSD, RetinaNet) en PyTorch, con el proceso de image-recognition (2026-11-24)
Decisión del usuario.
- **Por qué:** el enunciado recomienda KerasCV o Ultralytics. Pero KerasCV está congelado y su sucesor, keras-hub, apenas trae detectores de una etapa. torchvision aporta SSD [R2] y RetinaNet [R3] con pesos COCO, y para la entrega 2 aporta también Faster R-CNN. Todo en un solo venv, con la misma métrica y el mismo split.
- **Alternativa descartada:** seguir en TF/Keras como en recognition (más código propio y peor soporte).
- **Infraestructura replicada:** LOGBOOK, hooks, skills, SLURM, `experiments.csv`, `submissions/` y el pipeline `make bundle`.

### DEC-002: validación agrupada por escena, 10 % de las escenas, fija (2026-11-24)
- **Por qué no un split aleatorio por tile** (el del profesor, `train_test_split(test_size=0.1)`): los tiles de una misma escena son vecinos y comparten iluminación, fecha y estilo urbano, y es probable que algunos se solapen. Un split aleatorio por tile mete en val información de las escenas de train y sobreestima el mAP.
- Train y test del challenge no comparten escenas (581 frente a 68), y la validación debe imitar esa condición.
- **Cómo se eligen las escenas de val:** entre 200 barajados con semilla 0, el que deja en val una proporción de imágenes y de cajas de cada clase más próxima al 10 %. Solo se miran las etiquetas, nunca un modelo.
- El split queda versionado en `experiments/splits/val_scenes.json` y todos los EXP lo usan.

### DEC-003: protocolo experimental de la entrega 1 (2026-11-24)
- **Selección:** un hold-out (DEC-002), una semilla y el mAP@50 de val con la métrica del challenge.
  - No hay validación cruzada: con 5 días y entrenamientos de horas, no cabe.
  - Las diferencias de ≲ 1 pp no son concluyentes sin el IC del bootstrap pareado (`tools/compare.py`).
- **Barrido:** un trabajo de SLURM por EXP con `sweep.py`, hasta 8 GPU en paralelo (QoS `standard`).
- **Configuración común de inferencia**, igual para todos los modelos: `conf` 0,001, `max_det` 1500 (máximo de objetos por imagen = 1029, p99 = 334) y NMS IoU 0,7 (por defecto en Ultralytics).
- **Test del challenge:** solo para el envío final, nunca para decidir.

### DEC-004: calendario (2026-11-24)
La entrega 1 cierra el 2026-11-29 a las 23:00. La entrega es la presentación (PDF, unos 10 minutos), que sale del mismo `make bundle` que el informe; además se sube al menos un modelo a Codabench.

| Fecha | Trabajo |
|---|---|
| 24–25/11 | Entorno, datos, métrica y smoke test |
| 25–26/11 | EXP-001..007 |
| 27/11 | Inferencia, envío y notebook |
| 28/11 | Informe y slides |
| 29/11 | Margen |

### DEC-005: presupuesto reducido y experimentos esenciales primero (2026-11-24)
Por ISS-004 (cola de standard-gpu estimada hasta el 5/12), el usuario elige encolar ya solo lo esencial para ganar prioridad:

| Experimento | Épocas | Comentario |
|---|---|---|
| EXP-001 (YOLO11n) | 50 (antes 60) | |
| EXP-002 (YOLO11s) | 50 | |
| EXP-006 (SSD300) | 24 | |
| EXP-007 (RetinaNet) | 24 | |

- EXP-003, EXP-004 y EXP-005 se envían solo si los primeros arrancan a tiempo.
- `--gres=gpu:1` sin tipo, para no restringir la cola. Riesgo: una V100 de 16 GB sería más lenta, de ahí el margen de `--time`. La métrica no depende de la GPU.
- Velocidades de los smoke: YOLO11n ~18 s por época con el 5 % sin caché; RetinaNet ~38 img/s.

### DEC-006: umbral de exportación del envío final 0.01 (2026-11-25)
- **Decisión del usuario:** subir el umbral de exportación de 0.001 a 0.01 para el envío final.
- **Motivo:** el primer envío (conf 0.001) quedó 2.º en mAP@50 pero con mAcc y mPrec muy por debajo del resto de equipos.
- **Fundamento, en val (EXP-008), no en test:**

  | conf | mAP@50 | mPrec | mAcc |
  |---|---|---|---|
  | 0.001 | 49,52 | 7,82 | 8,51 |
  | 0.01 | 49,30 (−0,22 pp, por debajo del ruido de ±1,3 pp del bootstrap de EXP-002) | 13,73 (casi el doble) | 15,60 (casi el doble) |

  - Con umbrales más altos el mAP@50 cae claramente: −1,1 pp con 0.05 y −6,8 pp con 0.25.
- **Matiz:** la motivación para revisar el umbral vino de ver el leaderboard; el valor elegido sale del barrido de val. No se usa la nota de test para elegirlo.
- **Aplicado en:**
  - `xview_detection.ipynb` (`EXPORT_CONF = 0.01`);
  - `delivery.yaml` (`infer_sweeps.sub`);
  - `submissions/EXP-002_c001/`.

---

## Referencias externas

- [R1] Lam, D. et al. (2018). *xView: Objects in Context in Overhead Imagery*. arXiv:1802.07856.
- [R2] Liu, W. et al. (2016). *SSD: Single Shot MultiBox Detector*. ECCV.
- [R3] Lin, T.-Y., Goyal, P., Girshick, R., He, K., Dollár, P. (2017). *Focal Loss for Dense Object Detection* (RetinaNet). ICCV.
- [R4] Redmon, J., Divvala, S., Girshick, R., Farhadi, A. (2016). *You Only Look Once: Unified, Real-Time Object Detection*. CVPR.
- [R5] Jocher, G., Qiu, J. (2024). *Ultralytics YOLO11* (software). https://github.com/ultralytics/ultralytics
- [R6] Everingham, M. et al. (2010). *The PASCAL Visual Object Classes (VOC) Challenge*. IJCV 88.
- [R7] Lin, T.-Y. et al. (2017). *Feature Pyramid Networks for Object Detection*. CVPR.
- [R8] Lin, T.-Y. et al. (2014). *Microsoft COCO: Common Objects in Context*. ECCV.

---

## Plantillas

<details>
<summary>EXP</summary>

```markdown
### EXP-###: <título>
- **Fecha:** AAAA-MM-DD · **Fase:** P# · **Base:** EXP-### · **Estado:** pendiente / enviado (job) / ejecutado / descartado
- **Hipótesis:** qué se espera y por qué.
- **Cambio:** el único factor que cambia respecto a la base.
- **Fundamento:** teoría con cita [C#, p. X] / [R#].
- **Configuración:** solo lo que difiere de la base; recursos SLURM.
- **Resultados:** run `<run_id>` (job) · mAP@50 · mRecall · mPrecision · mAcc · AP por clase · época del mejor modelo · s/época · observaciones de las curvas (train/val loss) y de la matriz de confusión.
- **Comparación:** Δ mAP@50 frente a la base con IC 95 % (`tools/compare.py`).
- **Conclusión:** ¿se confirma la hipótesis? ¿por qué sí o no?
- **Siguiente paso:**
```
</details>

<details>
<summary>CHG / ISS / IDEA / DEC</summary>

```markdown
### CHG-###: <título> (AAAA-MM-DD)
Qué cambió, dónde y por qué. Si afecta al modelo, es un EXP.

### ISS-###: <título> · abierta / resuelta (→ CHG/EXP-###)
Síntoma, causa y evidencia. Resolución.

### IDEA-###: <título> · prioridad alta/media/baja
- **Qué:** · **Por qué:** con cita · **Coste/riesgo:** · **Éxito:**

### DEC-###: <título> (AAAA-MM-DD)
Qué se decidió, alternativas descartadas y por qué.
```
</details>
