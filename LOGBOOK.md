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
| Etapa del curso | **Entrega final** (DEC-014, cierra el **12/01/2027 a las 23:55**): un solo informe de las dos competiciones (reconocimiento y detección) y un notebook por fase. Modelo de detección congelado (DEC-013, Codabench 55,18). Entregas 1 y 2 cerradas; la 3 (DEC-011) termina con el modelo final |
| Entorno | Magerit: `.venv` con Python 3.13.5, torch 2.6.0+cu124, Ultralytics 8.4.218 (CHG-001). GPU *pendiente de verificar* (`slurm/gpu_check.sbatch`) |
| Datos | Split por escena fijo (DEC-002): train 6838 / val 768 tiles (55 escenas). Export a YOLO en `cache/yolo` (CHG-002): 481 105 cajas, 7 descartadas, 44 344 recortadas al borde |
| Métrica | Port 1:1 de la del profesor (CHG-003), validado: GT → mAP 1; versión rápida == referencia |
| Mejor experimento | **Modelo final de la entrega 3 (DEC-013, EXP-028): ensemble de 4 con TTA: EXP-017b + EXP-005 + EXP-030 + EXP-033, 59,03 %** en val (+5,14 [+3,96; +6,61] frente al envío de la entrega 2, IC por escena). Igual que el de 5 (EXP-029d, 59,06), con un modelo menos. Mejor individual: EXP-032 con TTA, 55,78. Envío listo y verificado: `submissions/ens_final_f17b_y5_y30_y33/prediction.zip` (export corregido, ISS-010) |
| Referencia | Notebook del profesor (KerasCV YOLOv8-xs, 40 épocas, split aleatorio por tile): mAP 19,73 %, mRecall 21,07 %, mPrecision 37,37 %, mAccuracy 33,92 %. No comparable con nuestro split |
| Próximo paso | **Entrega final (DEC-014):** cabos sueltos (EXP-036 umbral + consenso; EXP-084 de reconocimiento), notebooks por fase (falta el de la fase 3 de detección y los de las fases 4-5 de reconocimiento), informe único redactado de nuevo con los intermedios como base, uso de CeSViMa, y slides de la fase 3 si da tiempo. Antes: **Entrega 3** (DEC-011): inventario en `experiments/experimentos.csv`. Hechos hasta el 22/12: EXP-003..005, 014b, 017b/c, 018–025, 029–035. RT-DETR (EXP-035) y los negativos difíciles (EXP-025) no dan mejoras concluyentes. Siguiente: EXP-024 completo (reescoring con features de YOLO), EXP-026 (clases raras) y la selección final EXP-028 (bootstrap por escena, ablación, reentreno en train+val) |

## Índice de experimentos

| ID | Fecha | Fase | Cambio respecto a la base | Base | mAP@50 | mRecall | mPrecision | mAcc | Run | Estado |
|----|-------|------|---------------------------|------|--------|---------|------------|------|-----|--------|
| EXP-001 | 2026-11-24 | P1 | YOLO11n COCO, 640, presupuesto 2,1 h (baseline, CHG-010) | — | 45,58 | 59,41 | 6,66 | 7,26 | `EXP-001_yolo11n` | validado (1394533) |
| EXP-002 | 2026-11-24 | P1 | Talla s (178 ép. con presupuesto 2,1 h, ISS-006) | EXP-001 | 49,52 | 61,98 | 7,82 | 8,51 | `EXP-002_yolo11s` | validado (1394534) |
| EXP-003 | 2026-12-19 | P1 | Talla m | EXP-002 | 52,91 | 63,03 | 8,95 | 9,48 | `EXP-003_yolo11m` | validado (1428148): +3,36 [+2,16; +4,53] |
| EXP-004 | 2026-12-19 | P2 | Desde cero (sin COCO) | EXP-001 | 44,23 | 59,61 | 6,40 | 7,06 | `EXP-004_yolo11n_scratch` | validado (1428149): −1,39 [−2,81; −0,27] |
| EXP-005 | 2026-12-19 | P3 | imgsz 1024 (talla s) | EXP-002 | 53,26 | 63,70 | 8,17 | 8,09 | `EXP-005_yolo11s_1024` | validado (1428150): +3,75 [+2,40; +5,04]; con NMS 0,5 + TTA 54,41 |
| EXP-006 | 2026-11-24 | P4 | SSD300-VGG16 COCO (torchvision) | — | 15,96 | 28,63 | 7,97 | 2,82 | `EXP-006_ssd300` | validado (1394535) |
| EXP-007 | 2026-11-24 | P4 | RetinaNet-R50-FPN v2 COCO (torchvision), 18 ép. | — | 31,90 | 54,79 | 2,61 | 3,12 | `EXP-007_retinanet` | validado (1394536) |
| EXP-008 | 2026-11-25 | P5 | Umbral de exportación 0.01 (DEC-006), sin reentrenar | EXP-002 | 49,30 | 60,13 | 13,73 | 15,60 | — | validado; 1.er envío (conf 0.001) Codabench 44,78 (2.º); envío final (conf 0.01) pendiente de subir |

| EXP-009 | 2026-12-14 | P6 | Faster R-CNN R50-FPN v2 COCO, entrada 800, 18 ép. (dos etapas) | EXP-007 | 44,17 | 68,62 | 4,14 | 5,96 | `EXP-009_frcnn` | validado (1421503); IC [+9,40, +14,25] frente a EXP-007 |
| EXP-010 | 2026-12-14 | P7 | Anclas RPN 16–256 | EXP-009 | 49,05 | 73,72 | 2,81 | 4,63 | `EXP-010_frcnn_anch16` | validado (1421504); IC [+3,50, +5,96] frente a EXP-009; frente a YOLO11s, [−1,10, +1,96], no concluyente |
| EXP-011 | 2026-12-14 | P7 | Entrada 1024 | EXP-009 | 46,11 | 71,15 | 4,09 | 5,90 | `EXP-011_frcnn_1024` | validado (1421505); IC [+0,88, +3,00] |
| EXP-012 | 2026-12-14 | P7 | Backbone MobileNetV3-Large-FPN (con su FPN y anclas) | EXP-009 | 18,57 | 48,90 | 1,66 | 3,09 | `EXP-012_frcnn_mbv3` | validado (1421506); IC [−27,69, −23,44] |
| EXP-013 | 2026-12-14 | P8 | Inferencia: NMS 0,5 en vez de 0,7 (y barrido de umbral) | EXP-010 | 50,99 | 72,99 | 4,88 | 8,11 | `EXP-010_frcnn_anch16` + `nms05` | validado; IC frente a NMS 0,7 [+1,60, +2,03]; frente a YOLO11s [−0,23, +2,89], no concluyente |
| EXP-014 | 2026-12-14 | P8 | Umbral de exportación por clase (rejilla 17⁴, CV por escenas) | EXP-002, EXP-010 | ver entrada | | | | — | validado (1422158): gana al global en CV |
| EXP-018 | 2026-12-19 | P10 | Diagnóstico de errores del modelo final (768 tiles) | EXP-010 + NMS 0,5 + TTA | 53,90 | | | | — | validado (1428098–100): el AP se pierde en el orden; fondo (+11,7 pp si se quitara), localización de Building (+4,2), clasificación Bus/Truck (+3,0) |
| EXP-019 | 2026-12-19 | P10 | Fusión de vistas: un voto por vista (A1) y sin k=1 (B) | EXP-010 + NMS 0,5 + TTA | 54,02 | | 3,63 | 6,05 | — | validado (1428123): A1 +0,12 [+0,04, +0,22], adoptado |
| EXP-020 | 2026-12-19 | P10 | Puntuación media × (k/8)^α × IoU^β | EXP-019 A1 | 54,02 | | | | — | validado: ningún α, β mejora a A1; C(2) −0,03 pp con −27 % cajas |
| EXP-021 | 2026-12-19 | P10 | Rescoring LightGBM (3 conjuntos de características, 5 particiones por escena) | EXP-019 A1 | 54,21 (agregado) | | | | — | validado (1428139): S3 +0,68 pp por partición, 5/5 mejoran; S1/S2 ≈ 0 |
| EXP-022 | 2026-12-19 | P10 | Cobertura YOLO11s frente a Faster R-CNN | — | | | | | — | validado: complementarios en coche/edificio (unión +6–8 pp de recall a top 100); YOLO no aporta Bus/Truck nuevos |
| EXP-023 | 2026-12-19 | P10 | Ensemble: pesos FRCNN/YOLO 1–3 × IoU 0,5/0,6 | ens_yolo_frcnn_tta | 56,16 | 74,29 | 3,92 | 6,39 | — | validado: 1:1 es lo mejor; IoU 0,6 +0,05, IC [−0,06; +0,18] no concluyente |
| EXP-028 | 2026-12-22 | P10 | Selección final: ablación + bootstrap por escenas | EXP-010 nms05 tta | | | | | `ens_final_f17b_y5_y30_y33` | validado §5.1–5.5: ensemble frente a control +5,14 [+3,96; +6,61] por escena; elegido el de 4 sin YOLO11m 640 (DEC-013); val 59,03; **Codabench 55,18** |
| EXP-036 | 2026-12-29 | P10 | Menos detecciones: umbral global × consenso entre miembros, sin reentrenar | EXP-028 (final, conf 0,001) | 58,65 (conf 0,01) | 69,07 | 13,05 | 18,01 | `experiments/exp036/` | validado (1442478): consenso dominado por el umbral; toda reducción cuesta mAP (conf 0,01: −0,39 [−0,51; −0,28], −56 % de cajas); envío sin cambios |
| EXP-024 | 2026-12-22 | P10 | Rescoring + características de otros detectores (`frcnn`: S4 vs S3; `ens`: E3 vs E2) | EXP-021 S3 / EXP-029d | | | | | `*_e24*` | validado: `frcnn` S4 frente a S3 +3,85 pp (5/5), agregado 57,89; `ens` E3 frente a E2 +0,09 (3/5), E4 59,29, IC [−0,15; +0,86] no concluyente |
| EXP-024a | 2026-12-19 | P10 | Ensemble 1:1 con FRCNN reescalado por S3 (y A1) | ens_yolo_frcnn_tta | 56,33 | 74,04 | 4,26 | 7,06 | — | validado: +0,22 pp, IC (conf 0,001) [−0,12; +0,54] no concluyente |
| EXP-029 | 2026-12-19 | P10 | Ensemble EXP-017b + EXP-005 + EXP-003 (TTA, 1:1:1) | ens_yolo_frcnn_tta | **58,41** | 73,76 | 5,13 | 8,07 | `ens_e29_17b_y5_y3` | validado (1428360): +2,18 [+1,53; +2,84] |
| EXP-029b | 2026-12-19 | P10 | Ensemble EXP-017b + EXP-005 + EXP-003 + EXP-030 (TTA, pesos iguales) | EXP-029 | **58,78** | 73,48 | 5,33 | 8,17 | `ens_e29_17b_y5_y3_y30` | validado (1428482): +0,37 [+0,16; +0,65] |
| EXP-029c | 2026-12-19 | P10 | Ensemble de 5: EXP-029b + EXP-032 | EXP-029b | 59,01 | 73,35 | 5,53 | 8,33 | `ens_e29_17b_y5_y3_y30_y32` | validado (1428519): +0,19 [−0,02; +0,43], no concluyente |
| EXP-029d | 2026-12-21 | P10 | Ensemble de 5: EXP-029b + EXP-033 (YOLO11l) | EXP-029b | **59,06** | 73,37 | 5,51 | 8,29 | `ens_e29_17b_y5_y3_y30_y33` | validado (1431574): +0,24 [+0,04; +0,41] |
| EXP-029e | 2026-12-22 | P10 | Ensemble de 6: EXP-029d + EXP-035 (RT-DETR-L) | EXP-029d | 59,20 | 73,81 | 4,96 | 7,93 | `ens_e29_5_rtdetr` | validado (1433333): +0,42 [+0,19; +0,75] a conf 0,01, pero +0,15 [−0,06; +0,48] a 0,001 (1433348): no concluyente |
| EXP-029f | 2026-12-22 | P10 | Ensemble de 6: EXP-029d + EXP-025 con TTA | EXP-029d | 59,15 | 73,07 | 5,64 | 8,37 | `ens_e29_5_hn` | validado (1433335): +0,11 [−0,05; +0,23], no concluyente |
| EXP-030 | 2026-12-19 | P10 | YOLO11m a 1024 | EXP-005 | 54,37 | 64,18 | 8,35 | 8,18 | `EXP-030_yolo11m_1024` | validado (1428367): 54,37, +1,09 [+0,17; +2,11] frente a EXP-005; con TTA 55,15 |
| EXP-032 | 2026-12-19 | P10 | Giros de 90° (transposición 0,5) | EXP-030 | 54,96 | 64,60 | 9,13 | 8,61 | `EXP-032_yolo11m_1024_rot90` | validado (1428402): 54,96, +0,55 [−0,49; +1,69] no concluyente; con TTA **55,78** |
| EXP-033 | 2026-12-21 | P10 | Talla l (batch 8) | EXP-032 | 55,02 | 64,57 | 8,60 | | `EXP-033_yolo11l_1024_rot90` | validado (1431416): 55,02, +0,06 frente a EXP-032; la talla se satura |
| EXP-034 | 2026-12-21 | P10 | Semilla 1 de EXP-030 y EXP-032 | EXP-030 / EXP-032 | | | | | `*_s1` | validado: s1 54,12 / 54,09; efecto de los giros +0,59 (s0) y −0,03 (s1), **sin efecto** |
| EXP-025 | 2026-12-21 | P10 | Negativos difíciles: ×2 el 15 % de tiles con más FP de fondo de Truck/Building | EXP-030 | 54,20 | 63,29 | 8,52 | 8,48 | `EXP-025_yolo11m_1024_hn` | validado (1431994): 54,20, −0,23 [−1,22; +0,85]; con TTA 55,27; en el ensemble +0,11 n.s. |
| EXP-035 | 2026-12-21 | P10 | Detector RT-DETR-L (AdamW 1e-4, 300 queries) | EXP-030 | 52,66 | 65,01 | 10,10 | 16,37 | `EXP-035_rtdetr_l_1024` | validado (1431949): −1,48 [−3,63; +0,45]; Bus +2,8, Truck +2,4, Small car −8,3 |
| EXP-014b | 2026-12-19 | P10 | Umbral por clase sobre el modelo final | EXP-010 + NMS 0,5 + TTA | | | | | — | validado: la CV no favorece el umbral por clase; umbral global |
| EXP-017b | 2026-12-19 | P10 | 36 épocas con giros | EXP-017 / EXP-017c | 52,54 | 72,17 | 5,20 | 8,72 | `EXP-017b_frcnn_rot90_36ep` | validado (1428151): +2,39 frente a 017c, +0,97 frente a 017; con TTA **55,31** |
| EXP-017c | 2026-12-19 | P10 | 36 épocas sin giros (control) | EXP-010 nms05 | 50,25 | 71,29 | 5,59 | 9,47 | `EXP-017c_frcnn_36ep` | validado (1428152): sobreajusta tras la época 17; −0,86 [−1,88; +0,08] |
| EXP-015 | 2026-12-17 | P9 | Muestreo por imagen: RPN 256→512 anclas, cabeza 512→2048 RoIs | EXP-010 + NMS 0,5 | | | | | `EXP-015_frcnn_samp` | validado (1425855): 51,47 (+0,48); IC [−0,43, +1,40] (1428039), no concluyente |
| EXP-016 | 2026-12-17 | P9 | Entrada 1024 | EXP-010 + NMS 0,5 | | | | | `EXP-016_frcnn_anch16_1024` | validado (1425856): 50,57 (−0,42); IC [−1,34, +0,72] (1428040), no concluyente |
| EXP-017 | 2026-12-17 | P9 | Giros aleatorios de 90° | EXP-010 + NMS 0,5 | | | | | `EXP-017_frcnn_rot90` | validado (1425857): 51,51 (+0,52); IC [−0,20, +1,35] (1428041), no concluyente |
---

## Experimentos

### EXP-036: menos detecciones exportadas, con umbral global y consenso entre miembros (DEC-014)
- **Fecha:** 2026-12-29 · **Base (control):** modelo final `ens_final_f17b_y5_y30_y33` con conf 0,001 (59,03; DEC-013) · **Estado:** ejecutado y validado (1442478, `debug`, 8 CPU, COMPLETED en 6 min 35 s, exit 0; `tools/exp036.py`, `experiments/exp036/`). Sin reentrenar.
- **Pregunta (del usuario, 2026-12-22):** ¿se puede enviar bastantes menos detecciones sin perder mAP@50, separando mejor el fondo?
- **Hipótesis:**
  - Una caja propuesta por un solo miembro del ensemble es casi siempre fondo. Quitarla debería reducir las detecciones a coste casi nulo, como pasó con las cajas de una sola vista de TTA en EXP-023 (−9,4 % de cajas, −0,03 pp).
  - **En contra:** el ensemble gana precisamente porque los miembros se equivocan en cosas distintas [R12]. EXP-028 mostró que el Faster R-CNN aporta +1,37 pp y que sus detecciones no coinciden con las de los YOLO.
- **Variantes (dos factores cruzados, sin reentrenar):**
  - umbral global sobre la confianza fusionada: 0,001 (control), 0,01, 0,02 y 0,05;
  - consenso mínimo k: un miembro con una caja de la misma clase con IoU ≥ 0,5. k = 1 (sin filtro), 2 o 3.
  - Bootstrap pareado por escena frente al control, como en EXP-028: 55 escenas y 200 réplicas.
- **Consenso de las cajas fusionadas** (540 519): k = 1 solo, 99 015 (18 %); k = 2, 93 384; k = 3, 121 532; k = 4, 226 588 (42 %).
- **Resultados** (val; mAP@50 y Δ con IC 95 % por escena; mAcc y mPrec cuentan todas las cajas exportadas):

  | conf | k | Cajas | Δ cajas | mAP@50 | Δ mAP@50 (IC 95 %) | mAcc | mPrec | Δ AP Bus / Truck |
  |---|---|---|---|---|---|---|---|---|
  | 0,001 | 1 | 540 519 | — | **59,03** | control | 8,2 | 5,4 | — |
  | 0,001 | 2 | 441 504 | −18 % | 58,42 | −0,61 [−0,77; −0,45] | 9,9 | 8,1 | −1,62 / −0,71 |
  | 0,001 | 3 | 348 120 | −36 % | 57,72 | −1,31 [−1,62; −1,02] | 12,5 | 11,5 | −3,49 / −1,45 |
  | 0,01 | 1 | 240 060 | −56 % | 58,65 | −0,39 [−0,51; −0,28] | 18,0 | 13,1 | −0,58 / −0,60 |
  | 0,01 | 2 | 230 815 | −57 % | 58,26 | −0,78 [−0,97; −0,62] | 18,7 | 14,6 | −1,77 / −0,89 |
  | 0,02 | 1 | 180 017 | −67 % | 58,39 | −0,65 [−0,79; −0,52] | 23,6 | 17,4 | −0,87 / −0,96 |
  | 0,02 | 2 | 176 481 | −67 % | 58,08 | −0,95 [−1,13; −0,78] | 24,0 | 18,5 | −1,86 / −1,13 |
  | 0,05 | 1 | 122 124 | −77 % | 57,62 | −1,42 [−1,62; −1,20] | 33,4 | 25,1 | −2,01 / −1,76 |
  | 0,05 | 2 | 121 466 | −78 % | 57,50 | −1,53 [−1,79; −1,27] | 33,6 | 25,5 | −2,41 / −1,81 |

- **Lectura:**
  - **Hipótesis refutada.** Las cajas de un solo miembro no son ruido: llevan 0,61 pp de mAP@50 (IC excluye el 0), sobre todo en Bus (−1,6 pp de AP) y Truck (−0,7).
  - Entre modelos distintos hay más complementariedad que entre vistas de TTA de un mismo modelo (EXP-023), coherente con la ablación de EXP-028.
  - **El consenso queda dominado por el umbral global:**
    - el consenso quita el 18 % de las cajas por −0,61 pp;
    - el umbral de 0,01 quita el 56 % por −0,39 pp;
    - y añadir el consenso a un umbral siempre empeora.
  - **Toda reducción de cajas cuesta mAP@50 de forma significativa.** La métrica VOC no penaliza los falsos positivos de confianza baja: solo alargan la cola de la curva PR [R6]. Por eso el umbral que maximiza mAP@50 es el mínimo.
  - mAcc y mPrec sí suben al recortar. Es el mismo compromiso que en EXP-008/013 y EXP-028 §5.4.
- **Decisión:** no cambia el envío (DEC-013: conf 0,001, sin filtro). Si se quisiera un envío con menos detecciones, la opción con menos coste es **solo umbral, 0,01**: −56 % de cajas, −0,39 pp, +9,8 pp de mAcc y +7,6 pp de mPrec. El consenso queda descartado.

### EXP-029: ensembles con los modelos nuevos (Faster R-CNN EXP-017b + YOLO11s a 1024 + YOLO11m, todos con NMS 0,5 y TTA)
- **Fecha:** 2026-12-19 · **Base:** `ens_yolo_frcnn_tta` (EXP-010 + EXP-002, 1:1; 56,11) · **Estado:** ejecutado y validado (1428356/358/360/362, CMP 1428357/359/361/363, todos COMPLETED)
- **Cambio:** los modelos que entran en la fusión, con `tools/ensemble.py`, pesos iguales e IoU 0,5 (EXP-023). Cada fila cambia un componente respecto a la anterior.
- **Fundamento:** promediar modelos que se equivocan distinto mejora la ordenación [R12]. EXP-022 muestra que FRCNN y YOLO son complementarios en las clases densas.

  | Ensemble | mAP@50 | Cajas | Small car | Bus | Truck | Building | IC Δ frente a la base (conf 0,01) |
  |---|---|---|---|---|---|---|---|
  | base: EXP-010 + EXP-002 | 56,11 | 630 095 | 80,85 | 55,84 | 19,14 | 68,60 | — |
  | EXP-017b + EXP-002 | 56,73 | 575 243 | 81,37 | 57,11 | 19,41 | 69,02 | +0,56 [+0,12; +0,99] |
  | EXP-017b + EXP-005 | 57,72 | 565 404 | 82,90 | 57,62 | 20,68 | 69,70 | +1,54 [+0,87; +2,23] |
  | **EXP-017b + EXP-005 + EXP-003** | **58,41** | 547 109 | 83,26 | 59,09 | 21,47 | 69,80 | **+2,18 [+1,53; +2,84]** |
  | EXP-010 + EXP-017b + EXP-005 + EXP-003 | 58,26 | 622 460 | 83,06 | 58,73 | 21,23 | 70,02 | +2,14 [+1,61; +2,67] |

  - mAcc / mPrec a conf 0,001 del mejor: 8,07 / 5,13, frente a 6,97 / 4,24 de la base; mRec 73,76.
- **Conclusión:**
  - Cada mejora individual (EXP-017b, EXP-005, EXP-003) se traslada al ensemble.
  - El de 3 modelos es el **mejor resultado del proyecto: 58,41 en val**.
  - Añadir un segundo Faster R-CNN (EXP-010, correlacionado con EXP-017b) no aporta.
  - Es una combinación de una y dos etapas. Como "mejor modelo de dos etapas" sigue figurando EXP-017b con TTA (55,31).

### EXP-028: selección final (plan §5)
- **Fecha:** 2026-12-22 · **Control:** EXP-010 + NMS 0,5 + TTA (modelo enviado en la entrega 2, 53,90) · **Estado:** §5.1–5.5 ejecutados y validados; envío subido a Codabench por el usuario (nota abajo). Lanzado a petición del usuario ("sigue con EXP-028").
- **§5.1, mejor individual frente a mejor combinación, con ablación:**
  - individuales: EXP-032 con TTA (55,78) y EXP-017b con TTA (55,31);
  - ensembles: EXP-029b (4), EXP-029d (5), EXP-029e (6, + RT-DETR-L) y EXP-029d con el rescoring E4 de EXP-024;
  - ablación: EXP-029d quitando un miembro cada vez (5 ensembles de 4, la misma `fusion.fuse` que `tools/ensemble.py`).
- **§5.2, incertidumbre por escenas:**
  - bootstrap pareado que remuestrea las 55 escenas de val completas (con reemplazo; el mismo remuestreo para los dos miembros del par), conf 0,001, 200 réplicas;
  - dependencia de zonas: la diferencia se recalcula quitando cada escena (jackknife). Se dan el rango, los cambios de signo y las 3 escenas más influyentes.
  - El bootstrap por escena respeta la correlación entre tiles de una misma escena, a diferencia del bootstrap por imagen usado hasta ahora (`compare.py`), así que sus IC son más anchos y más honestos. Remuestrear los conglomerados completos es el bootstrap por bloques o conglomerados [R19].
- **§5.3, criterio:** se elige la variante con mejora consistente (IC por escena > 0). Si la diferencia es incierta, la más sencilla. Las pérdidas en Truck o Bus y el coste (número de modelos, ms/tile) se explican.
- **Resultados §5.1–5.3** (1433379, COMPLETED en 16 min; `experiments/exp028/`). Conf 0,001; IC 95 % por escena, 200 réplicas:

  | Variante | mAP@50 | Small car | Bus | Truck | Building | Cajas/tile |
  |---|---|---|---|---|---|---|
  | control (EXP-010 + TTA) | 53,91 | 78,96 | 52,82 | 17,57 | 66,31 | 949 |
  | EXP-032 + TTA (mejor individual) | 55,78 | 82,22 | 54,33 | 19,68 | 66,87 | 521 |
  | EXP-017b + TTA | 55,31 | 79,79 | 55,38 | 18,36 | 67,71 | 820 |
  | ensemble de 4 (EXP-029b) | 58,78 | 83,66 | 59,46 | 21,88 | 70,12 | 706 |
  | **ensemble de 5 (EXP-029d)** | **59,06** | 83,74 | 59,71 | 22,56 | 70,21 | 696 |
  | ensemble de 6 + RT-DETR (EXP-029e) | 59,20 | 83,33 | 60,40 | 23,22 | 69,87 | 729 |
  | EXP-029d + rescoring E4 | 59,29 | 83,62 | 59,08 | 22,64 | 71,84 | 696 |

  | Par (base → nueva) | Δ pp | IC 95 % por escena | Sin una escena (jackknife) |
  |---|---|---|---|
  | control → ensemble de 5 | +5,14 | [+3,96; +6,61] **mejora** | [+4,83; +5,44], sin cambios de signo |
  | EXP-032 → ensemble de 5 | +3,28 | [+2,58; +4,29] **mejora** | [+3,08; +3,52], sin cambios de signo |
  | EXP-017b → ensemble de 5 | +3,75 | [+2,46; +4,77] **mejora** | |
  | control → EXP-032 | +1,86 | [+0,33; +3,15] mejora | |
  | ensemble de 5 → + RT-DETR | +0,15 | [−0,06; +0,44] no concluyente | [+0,10; +0,27] |
  | ensemble de 5 → + E4 | +0,24 | [−0,28; +1,16] no concluyente | [+0,14; +0,47] |

  **Ablación** (ensemble de 5 frente a quitar un miembro):

  | Miembro quitado | mAP@50 sin él | Aportación | IC 95 % por escena |
  |---|---|---|---|
  | EXP-017b (FRCNN 36 épocas) | 57,68 | +1,37 | [+0,99; +1,65] **mejora** |
  | EXP-033 (YOLO11l 1024) | 58,78 | +0,28 | [−0,01; +0,45], P = 0,03 (con otra semilla del remuestreo, ens4 → ens5: [+0,03; +0,43]); en el límite |
  | EXP-030 (YOLO11m 1024) | 58,89 | +0,17 | [−0,05; +0,43] |
  | EXP-005 (YOLO11s 1024) | 58,98 | +0,08 | [−0,13; +0,31] |
  | EXP-003 (YOLO11m 640) | 59,03 | +0,02 | [−0,19; +0,24] |

  - La combinación gana al mejor individual y al control con margen. Ninguna escena sola cambia la conclusión: el jackknife se mueve ±0,3 pp. **No depende de unas pocas zonas.**
  - El componente clave es el detector de dos etapas (+1,37, sobre todo en Bus y Building). Los YOLO son redundantes entre sí: cada uno aporta poco.
  - Los quitar-uno de Truck no muestran ningún miembro imprescindible para Truck, salvo EXP-017b (−0,94 pp) y EXP-033 (−0,68 pp).
- **Elección (DEC-013):** ensemble de 4: EXP-017b + EXP-005 + EXP-030 + EXP-033, todos con TTA (`ens_final_f17b_y5_y30_y33`, 59,03 en val).

- **§5.4, umbrales con el modelo elegido** (val `ens_final_f17b_y5_y30_y33` 59,03, 1433397; barrido 1433398; umbral por clase 1433399):
  - **Barrido del umbral global:**

    | conf | mAP@50 | mAcc | mPrec | mRec | Cajas |
    |---|---|---|---|---|---|
    | **0,001** | **59,04** | 8,2 | 5,4 | 73,6 | 540 519 |
    | 0,01 | 58,65 | 18,0 | 13,1 | 69,1 | 240 060 |
    | 0,05 | 57,62 | 33,4 | 25,1 | 64,5 | 122 124 |
    | 0,25 | 51,22 | 53,6 | 44,7 | 51,1 | 60 268 |
    | 0,4 | 44,94 | 55,8 | 51,0 | 42,0 | 44 884 |

    El tope de 1500 cajas por tile no actúa: con `max_det` 1000 la diferencia es menor de 0,01 pp.
  - **Umbral por clase** (repetición de EXP-014, CV de 2 particiones por escena):
    - con la salvaguarda de mAP: +11–12 pp de mAcc, pero −0,7 y −0,1 pp de mAP en las dos particiones;
    - con la media de las 4 métricas: mixto (+0,5 y −3,1 pp de mAP).
    - Como en EXP-014/014b, el umbral por clase no gana de forma consistente.
  - **Configuraciones:**
    - **ranking** (la que decide, mAP@50): umbral global 0,001;
    - **precisión** (separada, solo si se quiere priorizar mAcc y mPrec): umbral global 0,25–0,4, con mAP 51–45.
- **§5.5, predicciones de test regeneradas y verificadas:**
  - 4 miembros con TTA en L40S (1433400–403: 174 / 29 / 37 / 43 ms/tile, unos 283 ms/tile en total más la fusión) y ensemble de test (1433404).
  - La primera verificación (1433405) **falló**: 511 cajas con x1 = x2 o y1 = y2. Investigándolo apareció ISS-010: el export truncaba las coordenadas con `int()`.
  - Corregido (CHG-029) y regenerado (1433414): `submissions/ens_final_f17b_y5_y30_y33/prediction.zip`, 852 imágenes, 630 624 detecciones (740 por imagen, máx. 1500), conf mínima 0,001. **Verificación OK** (1433415).
  - **Nota de Codabench (test; aportada por el usuario el 2026-12-29; no se usa para decidir):** mAP@50 **55,18** · Mean Accuracy 8,77 · Mean Precision 5,35 · Mean Recall 75,03.
    - Frente al envío de la entrega 2 (`EXP-010_nms05_tta`, 48,36): +6,82 pp en test, del orden de lo que mejora en val (+5,14) más la corrección del export (ISS-010: −0,63 pp en val con el truncamiento, que sí sufrió el envío de la entrega 2).
    - El hueco val → test (59,03 → 55,18, −3,85 pp) es parecido al de la entrega 2 (53,90 → 48,36, −5,54 pp, con truncamiento) y al de la 1 (49,52 → 44,78). Val y test son escenas distintas, así que el hueco no indica por sí solo un sobreajuste a val. No se ha cuantificado cuánto varía el nivel absoluto entre conjuntos de escenas.

### EXP-025: negativos difíciles para Truck y Building (IDEA-008)
- **Fecha:** 2026-12-21 · **Base:** EXP-030 (YOLO11m a 1024, sin giros; 54,37, con TTA 55,15) · **Estado:** predicción en train 1431990 (`debug-gpu`): npz válido, pero el trabajo falló después (ISS-009). Cadena relanzada: selección 1431993 (`debug`, CPU) → entrenamiento 1431994 (`standard-gpu`, L40S, `--time` 2:55). Lanzado a petición del usuario ("lanza los negativos difíciles").
- **Cambio (un factor):** la lista de entrenamiento. El 15 % de los tiles de train con más FP de fondo de Truck y Building aparece dos veces.
  - **FP de fondo:** detección de EXP-030 sobre train con score ≥ 0,25 e IoU < 0,1 con todas las cajas reales, de cualquier clase. Es el error de fondo de TIDE, t_b = 0,1 [R14].
  - **Puntuación del tile:** suma de los scores de esos FP.
  - Mismo presupuesto (`time` 2,6 h). Las épocas son un 15 % más largas, así que el número de iteraciones es parecido y hay menos épocas.
  - Base EXP-030 y no EXP-032 (IDEA-008): los giros no tienen efecto (EXP-034), y así comparte base con EXP-035.
- **Hipótesis:** EXP-018 mide que el error dominante de la clase más débil son los FP de fondo (quitarlos subiría Truck +23,7 pp y Building +6,0). Ver más a menudo los tiles donde el modelo los comete debería bajar su puntuación y mejorar la precisión en la parte alta del ranking.
- **Fundamento:** minería de ejemplos difíciles: entrenar más con los ejemplos que el modelo actual falla. OHEM lo hace con las RoI de mayor pérdida en cada iteración [R17]. Nuestra versión es offline y por imagen (sobremuestreo de tiles), una adaptación heurística de esa idea, no el método del artículo.
- **Riesgos:**
  - Las predicciones sobre train están sesgadas por la memorización: el modelo ya vio esos tiles, así que encuentra menos FP que en datos nuevos. `hard_negatives.py` compara la tasa de FP de fondo por tile en train y en val para medirlo.
  - EXP-018 vio tejados sin anotar entre los FP de fondo. Sobremuestrear esos tiles enseña a suprimir objetos reales no etiquetados.
- **Criterio:** IC del bootstrap frente a EXP-030 > 0 (con la referencia del ruido entre semillas de EXP-034, 0,25–0,87 pp), con subida de AP en Truck y Building; después, que aporte al ensemble.
- **Selección** (1431993, COMPLETED en 54 s; `experiments/hard_negatives/EXP-030_yolo11m_1024.json`):
  - **FP de fondo por tile** (conf ≥ 0,25): en train, Truck 0,46 y Building 5,02; en val, 0,56 y 6,73. Train da el 83 % y el 75 % de la tasa de val. El sesgo por memorización existe pero es moderado: los FP de train sirven para elegir tiles.
  - **Tiles elegidos:** 1026 (15 % de train, score mínimo 4,59). Concentran el 35 % de los FP de fondo de Truck y el 48 % de los de Building.
  - Lista de entrenamiento: 7864 imágenes (6838 + 1026).
  - **Confusión del factor:** como la puntuación suma los FP y Building tiene unas 10 veces más, la selección la dominan los tiles densos en edificios. Esos tiles contienen el 39 % de los Building anotados de train (96 757 de 249 288), frente al 15 % de Truck (1452 de 9515). Así que EXP-025 sobremuestrea también positivos de Building, no solo fondo difícil. Si mejora Building pero no Truck, no se podrá separar una cosa de la otra. La variante natural sería puntuar solo con Truck.
- **Resultado** (1431994, COMPLETED en 2 h 38 min, sin errores): **54,20** · mRec 63,29 · mPrec 8,52 · Small car 81,39 · Bus 53,00 · Truck 17,26 · Building 65,16.
  - 73 épocas (7864 imágenes por época), la mejor en la 34; EXP-030 tuvo la mejor en la 54.
  - **Frente a EXP-030** (CMP 1433331, conf 0,01): −0,23 [−1,22; +0,85], no concluyente. Truck −0,6 y Building −0,4: **no baja los FP de fondo** lo bastante para notarse.
  - **TTA** (1433332): 55,27, frente a 55,15 de EXP-030 con TTA.
  - **Ensemble EXP-029d + EXP-025 con TTA** (`ens_e29_5_hn`, 1433335/336): 59,15, +0,11 [−0,05; +0,23], no concluyente.
- **Conclusión:** el sobremuestreo de tiles con FP de fondo, tal como está (dominado por Building), no mejora. Se cierra IDEA-008 en esta forma. La variante puntuando solo Truck queda como idea de baja prioridad: el efecto esperable es pequeño y el ruido entre semillas es de 0,3–0,9 pp.


### EXP-035: RT-DETR-L a 1024 (IDEA-007)
- **Fecha:** 2026-12-21 · **Base:** EXP-030 (YOLO11m a 1024, sin giros; 54,37, con TTA 55,15) · **Estado:** smoke validado (1431948); run enviado (1431949, `standard-gpu`, L40S, `--time` 3:50). Lanzado a petición del usuario ("lanza RT-DETR").
- **Cambio (un factor):** el detector, YOLO11m → RT-DETR-L (pesos COCO `rtdetr-l.pt`), con la misma entrada (1024), los mismos aumentos y el mismo batch (16).
  - La receta de optimización va con el detector: AdamW, lr 1e-4, weight decay 1e-4 [R16]. El `optimizer='auto'` de Ultralytics elegiría SGD 0,01 con tantas iteraciones, demasiado alto para un decoder de transformer. Sin el warm-up del bias a 0,1 (`warmup_bias_lr` 0).
  - Presupuesto `time` 3,4 h (como EXP-033) en vez de 2,6: RT-DETR va a unos 240 s/época según el smoke (YOLO11m, unos 100), y con 2,6 h haría solo unas 36 épocas. Así que el presupuesto en épocas es menor que el de la base, no mayor.
  - **Smoke** (1431948, COMPLETED en 1 min 47 s, r2n2): entrena, valida y predice con la clase `RTDETR` sin errores; 14,7 GB con batch 8 a 1024; 3,6 it/s. Ultralytics reasigna 2 de las 4 filas de la cabeza de clases desde COCO por nombre (Bus, Truck). Con 86 iteraciones y el lr aún en warm-up, mAP ≈ 0 (esperable).
  - **Sin giros:** IDEA-007 los proponía, pero EXP-034 muestra que no tienen efecto en YOLO, así que la base es EXP-030.
  - **300 queries** (valor por defecto, compatible con los pesos COCO): limita a 300 detecciones por tile. En val, 8 de 768 tiles tienen más objetos; el límite deja fuera como mucho 1552 de 46 949 objetos (3,3 %).
  - Sin TTA: Ultralytics no admite `augment` en RT-DETR (vuelve a escala única).
- **Hipótesis:** como modelo individual, probablemente peor que YOLO11m en objetos pequeños y tiles densos. Pero predice por conjuntos, sin NMS ni anclas [R16], así que sus errores deberían estar menos correlacionados con YOLO y Faster R-CNN y aportar al ensemble (EXP-022, EXP-029).
- **Criterio:** IC > 0 del ensemble EXP-029d + EXP-035 frente a EXP-029d (59,06). Como modelo solo, se compara con EXP-030 por bootstrap.
- **Resultado** (1431949, COMPLETED en 3 h 26 min, L40S, sin errores): **52,66** · mRec 65,01 · mPrec 10,10 · mAcc 16,37 · Small car 73,04 · Bus **55,47** · Truck **20,30** · Building 61,83.
  - 58 épocas a unos 210 s/época; la mejor, la 27. Desde ahí el mAP de val se estanca y baja un poco (52,0 en la última), así que más presupuesto no habría ayudado.
  - **Frente a EXP-030** (CMP 1433330, conf 0,01): −1,48 [−3,63; +0,45], no concluyente.
    - Por clase: gana en Bus (+2,8) y Truck (+2,4), las clases más débiles, y pierde en Small car (−8,3) y Building (−3,7).
    - La pérdida en Small car cuadra con el límite de 300 queries y con la debilidad conocida de los DETR en objetos pequeños, aunque aquí no está aislada.
  - **Ensemble EXP-029d + EXP-035** (`ens_e29_5_rtdetr`, 1433333, pesos 1:1, IoU 0,5): **59,20** (+0,14 frente a 59,06) · Small car 83,33 (−0,41) · Bus 60,40 (+0,69) · Truck 23,22 (+0,66) · Building 69,87 (−0,34).
    - Bootstrap a conf 0,01 (1433334): +0,42 [+0,19; +0,75], mejora.
    - Con el corte a 0,01 la ganancia sale mayor que a 0,001: es la advertencia de siempre sobre el corte (EXP-021).
    - **Bootstrap a conf 0,001** (1433348, 200 réplicas; el umbral real de exportación): +0,15 [−0,06; +0,48], P(Δ ≤ 0) = 0,11, **no concluyente**.
- **Conclusión:** RT-DETR solo es peor que YOLO11m, pero aporta algo de diversidad en Bus y Truck. Al umbral de exportación, la mejora del ensemble (+0,15) no se distingue de 0. EXP-029d (59,06) sigue siendo el mejor confirmado; EXP-029e (59,20) queda como candidato para la selección final (EXP-028).

### EXP-033: YOLO11l a 1024 con giros
- **Fecha:** 2026-12-21 · **Base:** EXP-032 (YOLO11m a 1024 con giros; 54,96, con TTA 55,78) · **Estado:** enviado (1431416, `standard-gpu`, L40S, `--time` 3:50, `time` 3,4 h). Propuesta 1 de `next-ideas`, lanzada a petición del usuario.
- **Cambio (un factor):** talla m → l.
  - Con **batch 8** en vez de 16: m a 1024 con batch 16 ya llega a 39 GB de los 48 de la L40S. Ultralytics acumula gradientes hasta `nbs` = 64, así que el batch efectivo de optimización es el mismo; solo cambia la estadística de BatchNorm por paso.
  - Pesos `yolo11l.pt` (COCO) descargados en el nodo de acceso con `tools/fetch_weights.py yolo11l.pt` (solo descarga).
- **Hipótesis:** la talla aún no satura. Cada salto n → s → m dio unos +3,4 pp, y m a 1024 aún sumó +1,1 sobre s a 1024 [R5]. Las curvas de m alcanzan su máximo hacia la época 50–60, así que el límite es la capacidad, no el presupuesto.
- **Coste y riesgo:** se esperan unos 150 s/época, unas 80 épocas en 3,4 h. Riesgo de memoria a pesar de batch 8.
- **Criterio:** IC del bootstrap frente a EXP-032 > 0; después, que mejore el ensemble.
- **Resultado** (1431416, COMPLETED en 3 h 25 min, L40S, sin errores de memoria con batch 8): **55,02** · mRec 64,57 · mPrec 8,60 · Small car 81,33 · Bus 53,25 · Truck 19,82 · Building 65,67.
  - 92 épocas a 134 s/época (1,18 veces m), la mejor en la 60.
  - Frente a EXP-032: +0,06 pp. Frente a la media de las dos semillas de EXP-032 (54,53): +0,5.
  - **La talla se satura**: de m a l se gana menos de 1 pp, frente a +3,4 por salto en tallas menores. Solo Truck sube algo (+1 pp).
  - **IC** (conf 0,01): frente a EXP-032, +0,11 [−1,01; +0,90], no concluyente; frente a EXP-032 semilla 1, +0,96 [−0,04; +1,79], no concluyente.
  - **TTA** (1431573): 55,77, igual que EXP-032 con TTA (55,78). Truck con TTA: 20,70, el mejor individual.
  - **Ensemble** EXP-029b + EXP-033 (5 modelos, 1431574/575): **59,06**, +0,24 [+0,04; +0,41] frente a EXP-029b, **mejora**. Bus 59,71 · Truck 22,56 · Small car 83,74 · Building 70,21.
- **Conclusión:** como modelo individual, l no se distingue de m. Sí aporta diversidad al ensemble, que pasa a ser el mejor confirmado (59,06).

### EXP-034: segunda semilla de EXP-030 y EXP-032 (efecto de los giros en YOLO)
- **Fecha:** 2026-12-21 · **Base:** EXP-030 / EXP-032 (semilla 0) · **Estado:** enviados (1431417 `EXP-030_yolo11m_1024_s1`, 1431418 `EXP-032_yolo11m_1024_rot90_s1`; `standard-gpu`, L40S, `--time` 2:55). Propuesta 3, lanzada a petición del usuario.
- **Cambio:** solo `seed` = 1, que afecta al orden de los datos, a los aumentos y a la inicialización de la cabeza.
- **Motivo:** el efecto de los giros (+0,55 pp [−0,49; +1,69]) es menor que el ruido esperable entre runs. La regla de la bitácora pide no concluir con ≲ 1 pp y una sola semilla. Con 2 semillas por brazo se estima ese ruido directamente: la diferencia entre semillas de un mismo brazo.
- **Criterio:** que el efecto medio de los giros (dos pares) sea mayor que la diferencia entre semillas, y que el IC pareado del par de semilla 1 tenga el mismo signo.
- **Resultado** (1431417/418, COMPLETED en 2 h 37 min cada uno, sin errores):

  | | Semilla 0 | Semilla 1 | Media | Diferencia entre semillas |
  |---|---|---|---|---|
  | sin giros (EXP-030) | 54,37 | 54,12 | 54,25 | 0,25 |
  | con giros (EXP-032) | 54,96 | 54,09 | 54,53 | 0,87 |
  | efecto de los giros | +0,59 | **−0,03** | +0,28 | |

  - Con la semilla 1, los giros no aportan nada. El efecto medio (+0,28) es menor que la diferencia entre semillas del brazo con giros (0,87).
  - El +0,59 de la semilla 0 era, en buena parte, ruido entre runs. Esa diferencia entre semillas es del orden de 0,3–0,9 pp en mAP@50 de val, y conviene tenerla en cuenta en adelante.
  - La señal de "mejor época más tardía" tampoco se repite: 54 frente a 49.
  - IC pareado de la semilla 1 (1431571): −0,03 [−0,93; +0,74].
- **Conclusión:** en YOLO, los giros de 90° no tienen un efecto apreciable. Ya había volteos en los dos ejes y mosaic, a diferencia de Faster R-CNN, que solo volteaba en horizontal.
  - Se dejan opcionales (`yolo_transpose`), sin adoptarlos como norma.
  - Las conclusiones de EXP-032 se corrigen en consecuencia: su "mejor modelo individual" (55,78 con TTA) se debe en parte a la semilla.


### EXP-032: YOLO11m a 1024 con giros de 90°
- **Fecha:** 2026-12-19 · **Base:** EXP-030 (YOLO11m a 1024, en curso) · **Estado:** enviado (1428402, `standard-gpu`, L40S, `--time` 2:55, `time` 2,6 h); depende (`afterok`) del smoke 1428401. Petición del usuario.
- **Cambio (un factor):** `yolo_transpose` 0,5 (CHG-022). Junto con los volteos ya activos, da giros aleatorios de 90°.
- **Hipótesis:** como en Faster R-CNN, los giros regularizan y amplían en la práctica el conjunto de entrenamiento.
  - Riesgo: YOLO ya usa mosaic y volteos, así que el margen puede ser menor que en EXP-017b, que no tenía volteos verticales.
  - El presupuesto es el mismo (2,6 h, unas 70 épocas). EXP-017b mostró que los giros rinden más con entrenamientos largos, así que el efecto puede quedar infraestimado.
- **Criterio:** IC del bootstrap frente a EXP-030 > 0.
- **Resultado** (1428402, COMPLETED en 2 h 37 min, L40S, sin errores):

  | Run | mAP@50 | mRec | mPrec | mAcc | Small car | Bus | Truck | Building | Épocas (mejor) |
  |---|---|---|---|---|---|---|---|---|---|
  | EXP-030 | 54,37 | 64,18 | 8,35 | 8,18 | 81,34 | 52,70 | 17,89 | 65,54 | 83 (49) |
  | EXP-032 | **54,96** | 64,60 | 9,13 | 8,61 | 82,09 | 53,48 | 18,80 | 65,46 | 83 (61) |

  - +0,59 pp, con mejora en coche, Bus y Truck, y Building igual. El coste por época es el mismo (113 s).
  - Curvas (`results.csv`): EXP-030 alcanza su máximo de mAP en val hacia la época 50 y luego baja (0,571 → 0,564). Con giros, el máximo llega más tarde (época 61) y la pérdida de val al final es menor (box 1,695 frente a 1,712). Es la misma señal de regularización que en EXP-017b.
  - **IC frente a EXP-030** (1428515, conf 0,01): +0,55 pp [−0,49; +1,69], P = 0,16, **no concluyente**. Con una sola semilla, la diferencia es del orden del ruido entre runs.
  - **NMS 0,5 + TTA** (1428516): **55,78**, frente a 55,15 de EXP-030 con TTA. Es el mejor modelo individual del proyecto, por delante de EXP-017b con TTA (55,31).
  - **Ensembles** (1428517–520), con IC frente al de 4 modelos (EXP-029b, 58,78):
    - EXP-030 sustituido por EXP-032: 58,85, +0,08 [−0,20; +0,37], no concluyente;
    - EXP-032 añadido (5 modelos): 59,01, +0,19 [−0,02; +0,43], P = 0,04, no concluyente.
- **Corrección (2026-12-21, EXP-034):** con una segunda semilla, el efecto de los giros desaparece (−0,03 pp). Lo que sigue se escribió con una sola semilla.
- **Conclusión:**
  - Los giros de 90° apuntan en la misma dirección en YOLO que en Faster R-CNN: más mAP, mejor época más tardía y menos sobreajuste al final. Pero con este presupuesto (83 épocas) la mejora no es significativa.
  - Se mantienen en las configuraciones nuevas porque no tienen coste y todas las señales son favorables.
  - Para confirmarlo harían falta más semillas o un entrenamiento más largo (en EXP-017b el efecto creció con la duración).

### EXP-030: YOLO11m a 1024
- **Fecha:** 2026-12-19 · **Base:** EXP-005 (YOLO11s a 1024, 53,26); factor: talla s → m. También se puede leer como EXP-003 con imgsz 1024. · **Estado:** enviado (1428367, `standard-gpu`, L40S, `--time` 2:55, presupuesto de Ultralytics `time` 2,6 h porque una época de m a 1024 cuesta unas 2,3 veces más)
- **Hipótesis:** los dos efectos (talla +3,4 pp, resolución +3,7 pp) son en parte aditivos. Atacan cosas distintas: capacidad frente a píxeles por objeto.
- **Resultado** (1428367, COMPLETED en 2 h 37 min, L40S, sin errores): **54,37** · mRec 64,18 · mPrec 8,35 · mAcc 8,18 · Small car 81,34 · Bus 52,70 · Truck 17,89 · Building 65,54.
  - 83 épocas a 113 s/época, la mejor en la 49.
  - +1,11 pp sobre EXP-005 y +1,46 sobre EXP-003: los efectos se suman solo en parte. Es el **mejor YOLO individual**.
  - **IC** (conf 0,01): frente a EXP-005, +1,09 [+0,17; +2,11], **mejora**; frente a EXP-003, +1,48 [+0,22; +2,65], **mejora**.
  - **NMS 0,5 + TTA** (1428479): **55,15**, el mejor YOLO.
  - **Ensembles** (1428480–483), con IC frente a `ens_e29_17b_y5_y3` (58,41):
    - EXP-017b + EXP-005 + EXP-030 (EXP-030 en lugar de EXP-003): 58,73, +0,33 [−0,04; +0,70], no concluyente;
    - **EXP-017b + EXP-005 + EXP-003 + EXP-030: 58,78**, +0,37 [+0,16; +0,65], **mejora**. Por clase: Small car 83,66, Bus 59,46, Truck 21,88, Building 70,12; mRec 73,48, mPrec 5,33, mAcc 8,17; 542 274 cajas.

### EXP-003 / EXP-004 / EXP-005: pruebas recuperadas de la entrega 1 (YOLO11m, YOLO11n desde cero, YOLO11s a 1024)
- **Fecha:** 2026-12-19 · **Fase:** P1/P2/P3, recuperadas en la entrega 3 (DEC-011) · **Estado:** ejecutado y validado (1428148/149/150, `standard-gpu`, L40S, COMPLETED en unas 2 h 07 min cada uno, sin errores); IC enviados (1428342/343/344)
- **Protocolo:** el de EXP-001/002, con presupuesto de 2,1 h y parada por paciencia, inferencia a conf 0,001, NMS 0,7 y 1500 detecciones.

  | Run | Factor | Base | mAP@50 | mRec | mPrec | mAcc | Small car | Bus | Truck | Building | Épocas (mejor) | s/época |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | EXP-003 | talla m | EXP-002 (49,52) | **52,91** | 63,03 | 8,95 | 9,48 | 79,36 | 52,33 | 16,50 | 63,45 | 166 (76) | 45,9 |
  | EXP-004 | sin preentrenar en COCO | EXP-001 (45,58) | 44,23 | 59,61 | 6,40 | 7,06 | 67,57 | 40,61 | 10,16 | 58,59 | 294 (254) | 25,9 |
  | EXP-005 | imgsz 1024 | EXP-002 (49,52) | **53,26** | 63,70 | 8,17 | 8,09 | 81,60 | 51,13 | 16,13 | 64,18 | 119 (61) | 63,9 |

- **Lectura:**
  - **Talla:** la tendencia n → s → m continúa (+3,4 pp de s a m) sin saturarse. ISS-006 ya apuntaba que el presupuesto no limitaba a las tallas pequeñas; con m tampoco: 166 épocas y la mejor en la 76.
  - **Resolución:** 1024 es el factor de una etapa con más efecto (+3,7 pp), sobre todo en Small car (+6,2). Es coherente con objetos de unos 23 px: a 640 ocupan unas 3 celdas del nivel de stride 8 (P3), el más fino de la pirámide [R7], y a 1024 pasan a unas 5. El coste es 2,3 veces más tiempo por época.
  - **Preentrenamiento:** desde cero, con el mismo presupuesto, pierde 1,4 pp. Aún mejoraba en la época 254, así que la diferencia es en parte de convergencia. El preentrenamiento en COCO acelera, pero con 2 h no es imprescindible.
  - Con estos resultados, **dos modelos de una etapa superan al mejor Faster R-CNN individual** (EXP-010 + NMS 0,5: 50,99). Habrá que matizar la comparación una frente a dos etapas de la entrega 2 en el informe final.
- **IC pareados** (conf 0,01):
  - EXP-003 frente a EXP-002: +3,36 pp [+2,16; +4,53], **mejora**;
  - EXP-005 frente a EXP-002: +3,75 pp [+2,40; +5,04], **mejora**;
  - EXP-004 frente a EXP-001: −1,39 pp [−2,81; −0,27], **empeora**.
- **Variantes de inferencia en val** (1428348–351, `debug-gpu`):

  | Run | Original (NMS 0,7) | NMS 0,5 | NMS 0,5 + TTA de Ultralytics |
  |---|---|---|---|
  | EXP-003 | 52,91 | 53,15 | 53,75 |
  | EXP-005 | 53,26 | 53,57 | **54,41** |

- **Siguiente paso:** ensembles con Faster R-CNN (EXP-029); candidato natural, YOLO11m a 1024.

### EXP-017b / EXP-017c: 36 épocas con y sin giros de 90° (Faster R-CNN)
- **Fecha:** 2026-12-19 · **Fase:** P10 · **Estado:** ejecutado y validado (1428151/152, `standard-gpu`, L40S, unas 2 h 02 min, sin errores); IC enviados (1428345, 1428347, 1428352; 1428346 compara contra la base con NMS 0,7 y no sirve)
- **Diseño:** las dos variantes usan las 36 épocas (`max_hours` 2,6, no se alcanzó) e inferencia con NMS 0,5. Con el control EXP-017c se separan los efectos de "más épocas" y "giros":
  - EXP-017b frente a EXP-017: duración, con giros;
  - EXP-017c frente a EXP-010 nms05: duración, sin giros;
  - EXP-017b frente a EXP-017c: giros, a 36 épocas.

  | Run | Épocas (mejor) | mAP@50 | mRec | mPrec | mAcc | Small car | Bus | Truck | Building |
  |---|---|---|---|---|---|---|---|---|---|
  | EXP-010 nms05 (18 ép.) | 18 | 50,99 | | | | | | | |
  | EXP-017 (18 ép., giros) | 18 (18) | 51,51 | 73,14 | | | 76,16 | 50,03 | 16,23 | 63,64 |
  | EXP-017c (36 ép.) | 36 (20) | 50,25 | 71,29 | 5,59 | 9,47 | 76,50 | 47,87 | 14,87 | 61,78 |
  | **EXP-017b (36 ép., giros)** | 36 (24) | **52,54** | 72,17 | 5,20 | 8,72 | 76,60 | **53,25** | 16,54 | 63,77 |

- **Curvas** (`runs/*/history.csv`):
  - sin giros, la pérdida de val sube a partir de la época 17 (0,932 → 0,996): **sobreajuste**, y duplicar épocas no ayuda (−0,7 pp);
  - con giros, se mantiene en torno a 0,923 hasta el final.
  - Los giros actúan como regularizador, y su efecto crece con la duración: +0,5 pp a 18 épocas, +2,3 pp a 36. La vista cenital no tiene una orientación privilegiada, así que los giros no generan imágenes fuera de distribución. Esto es heurística, sin cita verificada, igual que en EXP-017.
- **IC pareados** (conf 0,01):
  - EXP-017b frente a EXP-017c (giros a 36 épocas): +2,39 pp [+1,39; +3,49], **mejora**;
  - EXP-017b frente a EXP-017 (duración con giros): +0,97 pp [+0,18; +1,88], **mejora**;
  - EXP-017c frente a EXP-010 nms05 (duración sin giros): −0,86 pp [−1,88; +0,08], no concluyente; tiende a empeorar.
  - (1428346 comparó contra EXP-010 con NMS 0,7, que no es la base correcta; se descarta.)
- **Interacción:** giros y duración no son factores independientes. Los giros solo rinden de verdad con más épocas, y las épocas solo sirven con giros.
- **TTA de EXP-017b** (1428355, `--augment`, 8 vistas D4): **55,31** (NMS 0,5 sin TTA: 52,53), frente a 53,91 del modelo final de la entrega 2. Es el **mejor modelo individual** del proyecto.
- **Siguiente paso:** ensembles con YOLO (EXP-029).

### EXP-021: rescoring con LightGBM sobre la fusión A1
- **Fecha:** 2026-12-19 · **Base:** EXP-019 A1 (54,02) · **Estado:** ejecutado y validado (1428139, `debug`, 8 CPU, 1 min 34 s); bootstrap S3 frente al control enviado (1428154)
- **Hipótesis:** las características de consenso (EXP-018/019) y de contexto separan TP de FP mejor que la confianza sola.
- **Cambio:** un solo factor, la puntuación de cada detección exportada (mismas cajas). Se reordena con un clasificador TP/FP con gradient boosting [R15], sin descartar candidatos. Hay 727 248 candidatos, un 6,07 % positivos.
- **Resultados** (Δ mAP@50 medio por partición de escena; entre paréntesis, el agregado fuera de muestra):

  | Conjunto | Características | Δ por partición | Particiones que mejoran | Agregado |
  |---|---|---|---|---|
  | S1 | clase y confianza (control de la técnica) | +0,00 | 2/5 | 53,14 |
  | S2 | + consenso de vistas (k, estadísticos por vista, IoU media) | +0,01 | 3/5 | 53,21 |
  | **S3** | + geometría y contexto (área, aspecto, borde, rango, vecinos, IoU y confianza de otras clases) | **+0,68** | **5/5** | 54,21 (+0,19) |

  - S3 por clase (agregado): Small car 80,25 (+1,9), Bus 52,25, Truck 17,09, Building 67,26.
- **Lectura:**
  - El consenso de vistas ya está incluido en la confianza A1 y no aporta más (S2 ≈ S1).
  - Lo útil es el **contexto**: los solapes con otras clases y con vecinos atacan los errores de clasificación y de granularidad de EXP-018.
  - El agregado pierde parte de la ganancia porque mezcla 5 modelos con calibraciones distintas (CHG-020). Para test se entrenaría un único modelo con todo val.
  - Riesgo: val se usa a la vez para elegir el detector y para entrenar el rescoring. La CV por escenas lo controla.

- **Bootstrap pareado** (CMP 1428154, conf 0,01): Δ mAP@50 +0,03 pp, IC 95 % [−0,42; +0,52], **no concluyente**. A esa confianza: mAcc +4,89 y mPrec +3,17 pp, pero mRec −1,69 pp.
  - **Precaución:** el corte en 0,01 deja fuera cajas que el rescoring puntúa por debajo, así que no mide solo la ordenación.
  - **Repetido a conf 0,001 con 200 réplicas** (1428162, COMPLETED): mismas cajas y mismo recall. Solo cambia el orden: +0,19 pp, IC 95 % [−0,24; +0,68], P = 0,21, **no concluyente**.
  - Además, el agregado mezcla 5 modelos (CHG-020). Por ahora, la ganancia por partición (+0,68) no está confirmada en el conjunto de val agregado.

### EXP-024 (completo): rescoring con características de otros detectores
- **Fecha:** 2026-12-22 · **Base:** EXP-021 S3 (objetivo `frcnn`) y EXP-029d (objetivo `ens`, 59,06) · **Estado:** ejecutado y validado (1433359 `frcnn`, 1433360 `ens`; `debug`, 8 CPU; bootstrap 1433362/363). Lanzado a petición del usuario ("sigue con EXP-024 completo").
- **Hipótesis:** si otro detector ha visto el mismo objeto, una caja tiene más probabilidad de ser correcta. EXP-022 midió que FRCNN y YOLO se equivocan distinto; la confianza de un modelo no sabe nada de los otros.
- **Cambio:** las mismas cajas, reordenadas con el protocolo de EXP-021 (LightGBM, restricción monótona en la confianza propia, 5 particiones por escena, fuera de muestra). El factor son las características de miembro. Para cada candidato y cada detector m:
  - `iou_m`: mejor IoU con una caja de m de la misma clase;
  - `sb_m`: confianza de esa caja;
  - `s50_m` / `so50_m`: confianza máxima de m con IoU ≥ 0,5 en la misma clase / en otra clase;
  - más `n_agree` (miembros con `s50` ≥ 0,05) y `s50_mean`.
- **Dos objetivos:**
  - **`frcnn`** (el EXP-024 del plan): candidatos de EXP-021. S3 (réplica de EXP-021) → **S4 = S3 + los 4 YOLO** (EXP-005/003/030/033 con TTA; factor) → S5 = S4 + RT-DETR-L como testigo.
  - **`ens`** (EXP-024b): candidatos del ensemble EXP-029d. E1 (clase y confianza; control de la técnica) → E2 (+ contexto de S3 sin vistas) → **E3 = E2 + sus 5 miembros** (factor) → E4 = E3 + RT-DETR-L como testigo (aporta características, no cajas).
- **Fundamento:**
  - gradient boosting [R15];
  - usar las salidas de varios modelos como entrada de un segundo modelo entrenado fuera de muestra es *stacking* [R18];
  - la restricción monótona y la CV por escena vienen de EXP-021.
- **Riesgo:** val se reutiliza (eligió los detectores y ahora entrena el rescoring). La CV por escena lo controla, pero la estimación es interna. Las mejoras por partición de EXP-021 (+0,68) no se confirmaron en el agregado: hace falta el bootstrap a conf 0,001.
- **Criterio:** S4 > S3 y E3 > E2 en 5/5 particiones; después, bootstrap a conf 0,001 de E3 (o E4) frente a EXP-029d con IC > 0.
- **Resultados** (1433359/360, COMPLETED en 3 min y 2 min 19 s; `experiments/exp024/{frcnn,ens}/`):

  **Objetivo `frcnn`** (727 248 candidatos, 6,07 % TP; control A1, 54,02):

  | Conjunto | Δ por partición frente al control | Agregado | Small car | Bus | Truck | Building |
  |---|---|---|---|---|---|---|
  | S3 (réplica de EXP-021) | +0,68 (5/5) | 54,21 | 80,25 | 52,25 | 17,09 | 67,26 |
  | **S4 = S3 + 4 YOLO** | **+4,53 (5/5)** | **57,89** | 82,63 | 57,25 | 21,65 | 70,02 |
  | S5 = S4 + RT-DETR | +4,89 (5/5) | 58,33 | 82,42 | 58,23 | 22,40 | 70,25 |

  - **S4 frente a S3** (el factor): +3,85 pp por partición, **5/5** (+2,03 / +3,67 / +2,61 / +4,83 / +6,10).
  - S5 frente a S4: +0,36, 4/5.
  - **La hipótesis se confirma con margen:** que los YOLO vean una caja de FRCNN es muy informativo, sobre todo en Bus (+5,0) y Truck (+4,6).
  - Aun así, el techo es el ensemble: el rescoring no añade las cajas que solo encuentra YOLO, y S5 (58,33) queda por debajo de EXP-029d (59,06).

  **Objetivo `ens`** (534 797 candidatos, 8,32 % TP; control EXP-029d, 59,06):

  | Conjunto | Δ por partición frente al control | Agregado |
  |---|---|---|
  | E1 (clase y confianza; control) | +0,00 (4/5) | 58,73 |
  | E2 (+ contexto) | +0,70 (5/5) | 59,04 |
  | E3 (+ 5 miembros) | +0,79 (4/5) | 59,16 |
  | E4 (+ RT-DETR testigo) | +0,96 (4/5) | 59,29 |

  - Por pares: E2 frente a E1 +0,69 (5/5); **E3 frente a E2 +0,09 (3/5)**; E4 frente a E3 +0,18 (3/5).
  - Las características de los miembros apenas aportan sobre la confianza fusionada, que ya contiene sus votos. Lo útil es el contexto, como en EXP-021.
  - El agregado penaliza la mezcla de 5 calibraciones: E1 conserva el orden en cada partición y aun así pierde 0,33 en el agregado.
  - **Bootstrap a conf 0,001** (200 réplicas, frente a EXP-029d):
    - E4: +0,24 [−0,15; +0,86], P = 0,105 (1433362);
    - E2: −0,01 [−0,32; +0,48], P = 0,39 (1433363);
    - los dos **no concluyentes**.
- **Conclusión:**
  - Sobre un solo detector, el rescoring con evidencia de otros modelos funciona muy bien (+3,85 pp, 5/5). Pero lo que aporta ya lo recoge la fusión del ensemble.
  - Sobre el ensemble, la ganancia por partición (+0,7–1,0, sobre todo por el contexto) no se confirma en el agregado. EXP-029d sigue siendo el mejor confirmado.
  - E4 queda como candidato para EXP-028, igual que EXP-021 S3 y EXP-029e. Para test se entrenaría un único LightGBM con todo val, lo que evita la penalización por mezcla, pero entonces no queda val para medirlo: habría que decidirlo con CV.

### EXP-024 (primer paso): ensemble FRCNN + YOLO con las variantes de puntuación de FRCNN
- **Fecha:** 2026-12-19 · **Base:** `ens_yolo_frcnn_tta` (56,11) · **Estado:** ejecutado y validado (1428156/157, CMP 1428158/159; repetición a conf 0,001 en 1428163)
- **Cambio:** un solo factor, la puntuación de las detecciones de FRCNN que entran en la fusión 1:1 (IoU 0,5): A1 (EXP-019) o S3 (EXP-021, fuera de muestra).

  | Variante | mAP@50 | Cajas | IC Δ (conf 0,01) | Δ mAcc / mPrec (conf 0,01) |
  |---|---|---|---|---|
  | base (A_hist) | 56,11 | 630 095 | — | — |
  | `ens_e23_A1` | 56,15 | 628 760 | +0,04 [−0,01; +0,11], P = 0,09 | +0,05 / +0,02 |
  | `ens_e24_S3` | **56,33** | 621 585 | +0,04 [−0,35; +0,37] | +2,95 / +2,23 (mRec −1,82) |

- **Lectura:**
  - A1 conserva su pequeña ventaja dentro del ensemble, pero ya no es significativa.
  - S3 suma +0,22 pp a conf 0,001 (Small car +0,5 y Building +0,5; Truck −0,4), aunque el IC a conf 0,01 no lo confirma.
  - Lo que sí mejora de forma clara son mAcc y mPrec a igual confianza.
  - **IC a conf 0,001** (1428163, 200 réplicas): S3 +0,22 pp [−0,12; +0,54], P = 0,15, **no concluyente**.
  - **Decisión provisional:** el ensemble base sigue siendo la referencia. S3 se queda como candidato para EXP-028, que necesita más señal o una mejora consistente.
  - Pendiente: el plan original de EXP-024, añadir a las características del rescoring las de YOLO.

### EXP-022: cobertura de YOLO11s frente a Faster R-CNN (ambos con TTA)
- **Fecha:** 2026-12-19 · **Estado:** ejecutado y validado (1428140, 28 s)
- **Pregunta:** ¿qué objetos encuentra solo un modelo? Se responde a igual presupuesto de cajas por tile (a = FRCNN, b = YOLO; recall con IoU > 0,5 y la misma clase).

  | Presupuesto | Clase | Recall FRCNN | Recall YOLO | Recall unión | Solo FRCNN | Solo YOLO |
  |---|---|---|---|---|---|---|
  | top 100 | Small car | 64,0 | 60,6 | 69,8 | 1 710 | 1 085 |
  | top 100 | Building | 61,9 | 61,3 | 69,0 | 2 047 | 1 887 |
  | top 100 | Truck | 47,3 | 33,8 | 50,3 | 179 | 33 |
  | top 1500 | Bus | 95,0 | 70,2 | 95,8 | 153 | 5 |
  | top 1500 | Truck | 90,2 | 60,4 | 91,0 | 332 | 8 |
  | conf ≥ 0,25 | Small car | 83,6 | 83,2 | 89,3 | 1 137 | 1 055 |

- **Conclusión:**
  - En las clases densas (coche, edificio), con presupuesto ajustado, los modelos son **complementarios**: cada uno encuentra miles de objetos que el otro no tiene en su top. La unión gana entre 6 y 8 pp de recall. Esto explica la ganancia del ensemble (+3,9 pp, IDEA del ensemble).
  - En Bus y Truck, YOLO apenas aporta objetos nuevos (≤ 8 con todo el presupuesto). Su contribución ahí sería de **ordenación**, no de cobertura.

### EXP-023: pesos e IoU del ensemble FRCNN + YOLO (con TTA)
- **Fecha:** 2026-12-19 · **Base:** `ens_yolo_frcnn_tta` (1:1, IoU 0,5; 56,11) · **Estado:** ejecutado y validado (1428142–147); IC del mejor (1428155) y variante con A1 (1428156) enviados
- **Cambio:** los pesos FRCNN:YOLO (1, 2 o 3 frente a 1) y la IoU de fusión (0,5 o 0,6).

  | Pesos | IoU 0,5 | IoU 0,6 |
  |---|---|---|
  | 1:1 | 56,11 (reproduce la base) | **56,16** |
  | 2:1 | 55,88 | 55,95 |
  | 3:1 | 55,57 | 55,68 |

- **IC IoU 0,6 frente a 0,5** (1428155, conf 0,01): +0,05 [−0,06; +0,18], no concluyente; −0,8 pp de mAcc.
- **Conclusión:**
  - Dar más peso a FRCNN empeora el mAP de forma monótona (hasta −0,5 pp), aunque sea el mejor modelo individual. Es coherente con EXP-022: YOLO aporta sobre todo ordenación en las clases densas.
  - La IoU de 0,6 añade +0,05 pp y 62 000 cajas más, una diferencia previsiblemente no significativa (IC pendiente).

### EXP-014b: umbral por clase sobre el modelo final (EXP-010 + NMS 0,5 + TTA)
- **Fecha:** 2026-12-19 · **Base:** EXP-014 (sobre EXP-010 nms05 sin TTA) · **Estado:** ejecutado y validado (1428141, 18 s); salida en `experiments/infer/EXP-010_frcnn_anch16_nms05_tta_classthr.json`
- **Resultado:** igual que en EXP-014, la CV de 2 particiones por escena no favorece el umbral por clase.
  - **Criterio de la media de las 4 métricas:** el umbral por clase da 42,73 de mAP y 57,42 de mPrec, frente a 47,25 y 40,18 con un umbral global.
  - **Con salvaguarda de mAP:** 53,43 frente a 53,48, con +2,8 pp de mAcc.
- **Conclusión:** se mantiene el umbral global; la conclusión de EXP-014 se generaliza al modelo con TTA.

### EXP-019 / EXP-020: puntuación de la fusión de 8 vistas con los grupos fijos (sobre EXP-010 + NMS 0,5 + TTA)
- **Fecha:** 2026-12-19 · **Fase:** P10 (entrega 3) · **Base:** fusión histórica (A_hist, 53,90) · **Estado:** ejecutado y validado (1428123 `debug`, 2 min 55 s; bootstraps 1428124–127, todos COMPLETED; el primer envío, 1428113, falló por una tolerancia de 1e-9 demasiado estricta frente a la fusión guardada en GPU: diferencia de 1,8e-6 en mAP, mismo n_det)
- **Hipótesis** (EXP-018: la precisión sube con k a igual confianza): una puntuación que pese el consenso de vistas de otra forma ordena mejor que Σ/8.
- **Cambio (un factor: la puntuación del grupo; mismas cajas agrupadas, mismo corte de exportación ≤ 1500/tile y conf ≥ 0,001):**
  - A_hist = min(Σ de todos los miembros / 8, 1); A1 = una contribución por vista (Σ_v máx_v / 8); B = A_hist sin grupos de k = 1;
  - C(α) = media por vista × (k/8)^α; D(α, β) = C(α) × IoU_media^β.
  - α ∈ {0; 0,5; 1; 1,5; 2}, β ∈ {0; 0,5; 1}; con la regla de ampliar α a {3, 4} si el mejor quedaba en 2 (no hizo falta).
  - Comprobado: C(1) = A1 y A_hist reproduce la fusión guardada.
- **Fundamento:** WBF reescala la confianza por la fracción de modelos que coinciden [R12, §3]; aquí se generaliza con un exponente. La consistencia espacial (β) es heurística.
- **Resultados** (`experiments/exp019/`; mAP@50 val, cajas exportadas, mAcc / mPrec a conf 0,001):

  | Variante | mAP@50 | Cajas | mAcc | mPrec | IC Δ frente a A_hist (conf 0,01) |
  |---|---|---|---|---|---|
  | A_hist | 53,90 | 728 712 | 6,04 | 3,62 | — |
  | **A1** = C(1) | **54,02** | 727 248 | 6,05 | 3,63 | **+0,12 [+0,04; +0,22]**, mejora |
  | B (sin k = 1) | 53,87 | 664 416 | 6,59 | 3,96 | −0,02 [−0,04; −0,01] |
  | C(0) | 53,17 | 1 059 198 | 4,16 | 2,43 | |
  | C(0,5) | 53,95 | 884 716 | 4,98 | 2,95 | |
  | C(1,5) | 53,97 | 614 060 | 7,15 | 4,34 | |
  | C(2) | 53,87 | 533 490 | 8,20 | 5,02 | |
  | D(1; 0,5), mejor D | 54,01 | 700 302 | 6,28 | 3,78 | +0,07 [−0,07; +0,25], no concluyente |

  - **CV de 2 particiones por escena** (α, β elegidos en una mitad y evaluados en la otra): −0,41 y +0,21 pp frente a A_hist. Ajustar α y β no da una mejora robusta.
  - **Truck y Bus:** un α menor (0,5) no los mejora (Truck 17,42 frente a 17,58). La penalización k/8 no es demasiado fuerte (pregunta C del plan). β mejora algo Bus (hasta +0,6) pero empeora Truck.
- **Conclusión:** la fusión histórica ya está cerca del óptimo de esta familia.
  - Se adopta **A1** (un voto por vista y grupo): es la definición correcta del plan y aporta +0,12 pp significativos, aunque pequeños. Pasa a ser el control de EXP-021.
  - Para una configuración de **precisión** (separada del ranking, EXP-028 §4) son candidatas **C(2)** o **B**: −0,03 pp de mAP con un 27 % (o un 9 %) menos de cajas y +2,2 (o +0,6) pp de mAcc.

### EXP-018: post-proceso para exportar menos detecciones y ordenar mejor (sobre `EXP-010_frcnn_anch16_nms05_tta`)
- **Fecha:** 2026-12-18 · **Fase:** P9 · **Base:** EXP-010 + NMS 0,5 + TTA (envío de DEC-009) · **Estado:** **diagnóstico completo ejecutado y validado** (entrega 3, 2026-12-19; `tools/exp018.py`, trabajos 1428098/1428099/1428100 en `debug`, COMPLETED, 2–4 min cada uno). La supresión entre clases de `tools/postproc.py` sigue sin ejecutar en val completo
- **Motivación (usuario):** reducir el número de detecciones exportadas y puntuar mejor las correctas.
- **Hipótesis:** parte de los FP son la misma caja con otra clase (coche también como Truck). Una supresión entre clases (NMS agnóstica a la clase) los elimina, o los baja en el orden, sin perder TP.
- **Cambio:** (1) diagnóstico de los FP (duplicado, localización, otra clase, fondo); (2) supresión entre clases, dura (IoU 0,6/0,7/0,8) o suave (score × 0,1/0,3); (3) cada variante cruzada con conf 0.001–0.05.
- **Fundamento:** Faster R-CNN aplica NMS por clase de forma independiente [R9, §3.3], así que una misma región puede salir con varias clases. La NMS agnóstica y la supresión suave son heurísticas empíricas; la versión suave sigue la idea de Soft-NMS (bajar la confianza en lugar de eliminar), sin cita verificada aquí.
- **Indicio** (8 imágenes, no concluyente): la mayoría de los FP son fondo; los de otra clase son pocos y la supresión baja algo el mAP.
- **Resultados (entrega 3, plan §3; 768 tiles de val; `experiments/exp018/`):**
  - **Método:** `tools/exp018.py` reproduce el emparejamiento del evaluador (mismo mAP que `det_metrics`, comprobado con `assert`) y clasifica cada FP con las definiciones de TIDE [R14] (t_f = 0,5, t_b = 0,1; la prioridad es nuestra): duplicado > clasificación > localización > combinado > fondo.
    - Impacto: quita los FP de cada tipo por separado y reevalúa desde cero; oráculo con los TP primero.
    - TTA: recalcula la fusión desde las predicciones por vista (CHG-018) con `fusion.fuse_groups`. Es idéntica a la guardada: mAP 0,5390 y 728 712 detecciones en las dos.
  - **Variantes:** NMS 0,7 / NMS 0,5 / NMS 0,5 + TTA (final). mAP@50 49,05 / 50,99 / 53,90.
  - **Impacto de quitar cada tipo de FP sobre el modelo final** (Δ mAP@50 en pp; Δ AP por clase Small car / Bus / Truck / Building):

    | Sin… | Δ mAP | Small car | Bus | Truck | Building |
    |---|---|---|---|---|---|
    | duplicados | +0,1 | +0,2 | +0,0 | +0,0 | +0,4 |
    | clasificación | +3,0 | +0,8 | **+9,0** | +2,1 | +0,0 |
    | localización | +4,2 | +3,9 | +0,6 | +0,4 | **+11,9** |
    | combinados | +0,4 | +0,2 | +0,7 | +0,6 | +0,0 |
    | **fondo** | **+11,7** | +7,7 | +9,5 | **+23,7** | +6,0 |
    | todos los FP (= TP primero, oráculo) | +39,5 (93,4) | | | | |

    El orden fondo > localización > clasificación > combinados > duplicados se repite en las tres variantes. **El diagnóstico de 2026-12-16 (NMS 0,7) sigue valiendo**, y además cuadra: 532 797 FP de Building y 230 055 de Small car, como entonces. La única diferencia: NMS 0,5 eliminó los duplicados (quitarlos valía +1,35 pp con NMS 0,7 y +0,10 ahora).
  - **Ranking por clase** (FP por delante del primer acierto que alcanza el 50 % de recall; tipos dominantes):
    - Small car: conf 0,72, 1 280 FP (fondo 55 %, localización 36 %);
    - Bus: conf 0,43, 192 FP (**clasificación 55 %**, fondo 40 %);
    - Truck: conf 0,16, 2 661 FP (**fondo 69 %**, clasificación 22 %); el 75 % de recall llega a conf 0,02, con 14 040 FP;
    - Building: conf 0,64, 4 541 FP (**localización 65 %**, fondo 34 %).
    - Puntos de operación (recall / precisión): Truck 0,40 / 0,22 a conf 0,25; Bus 0,63 / 0,42; Small car 0,84 / 0,71; Building 0,76 / 0,50.
  - **Localización de Building** (FP con conf ≥ 0,25, `loc_fp_conf025.json`):
    - solo el 27 % tiene IoU ≥ 0,4;
    - el 59 % de las cajas tiene menos de la mitad del área de su GT y el 36 % toca ≥ 2 GT.
    - Son partes o agrupaciones de edificios (granularidad de la anotación), no cajas casi bien colocadas. En Small car sí son casi aciertos: el 46 % tiene IoU ≥ 0,4.
  - **Objetos omitidos:**
    - Con conf 0,001, solo 87 de 46 949 GT no tienen ninguna caja con IoU ≥ 0,1; el resto de omisiones son de mala localización (2 498, sobre todo Building y Small car). El recall máximo es del 90–95 %; **el AP se pierde en el orden, no en la cobertura**.
    - Con conf 0,25 faltan el 60 % de los Truck (651; el 47 % de ellos detectados con otra clase) y el 37 % de los Bus (224; el 53 % con otra clase).
  - **Auditoría de la TTA:**
    - Cajas por número de vistas k = 1…8: 68 470 / 100 187 / 107 543 / 99 363 / 80 004 / 68 190 / 63 536 / 141 419. Precisión: 0,26 % con k = 1 y 25,6 % con k = 8.
    - **Con la misma confianza media por vista, la precisión sube con k:** p. ej., en [0,5; 1], 3 % (k = 1) → 36 % (k = 4) → 73 % (k = 8); en [0,25; 0,5), 1,5 % → 29 %. El consenso aporta señal más allá de la confianza.
    - Las cajas de una sola vista recuperan solo **156 objetos exclusivos** (Small car 72, Building 83, Truck 1, Bus 0; el 0,3 % de los GT).
    - Quitarlas (avance de EXP-019 B): mAP@50 53,87 (−0,03 pp), 660 242 detecciones (−9,4 %), mAcc 6,04 → 6,63, mPrec 3,62 → 3,99.
    - Para Truck y Bus, la precisión con k ≤ 7 es < 1,4 %. No hay indicios de que la penalización k/8 sea demasiado fuerte para estas clases (pregunta C del plan): más bien lo contrario.
  - **Peculiaridad del evaluador** (FP cuyo GT de máximo IoU ya está cogido, con otro GT libre > 0,5): 5 casos. Despreciable.
  - **Revisión visual** (`figures/examples.png`, 6 escenas por fila, conf ≥ 0,25; muestra aleatoria, solo cualitativa):
    - los FP de clasificación son a menudo Bus sobre camiones o Small car sobre Truck, que son ambiguos a esta resolución;
    - entre los FP de fondo aparecen tejados sin anotar y bordes negros sin datos. Habría que revisar si faltan anotaciones (EXP-025).
- **Conclusión, según la tabla de decisión del plan:**
  - "El fondo aparece pronto en Building": **no**; en Building dominan los FP de localización por granularidad. **Sí** en Truck y Small car.
  - "Truck y Bus correctos aparecen tarde": **sí** en Truck (50 % de recall a conf 0,16); en Bus, la causa principal es la confusión de clase.
  - "Las vistas únicas recuperan objetos exclusivos": **no** (0,3 %).
  - "Duplicados entre las primeras": **no**.
  - "Cajas cerca de IoU 0,5": solo en Small car.
  - **Siguientes intervenciones:**
    - (1) **consenso** de vistas (EXP-019/020, con α ≥ 1, no menor) y **rescoring** con k, confianza por vista, área relativa y solapamientos con otras clases (EXP-021), en CPU;
    - (2) **negativos difíciles** de fondo para Truck/Small car (EXP-025), revisando anotaciones ausentes;
    - (3) **clases raras y confusión Bus/Truck** (EXP-026, y EXP-027 si persiste);
    - el NMS y la fusión de coordenadas no son prioritarios.

### EXP-015: muestreo de la RPN y de la cabeza por imagen (sobre EXP-010 + NMS 0,5)
- **Fecha:** 2026-12-17 · **Fase:** P9 · **Base:** EXP-010 evaluado con NMS 0,5 (`EXP-010_frcnn_anch16_nms05`, 50,99) · **Estado:** ejecutado y validado (1425855, L40S r2n10, 1 h 37 min, COMPLETED, exit 0, sin errores; smoke 1425854 OK). IC no calculado
- **Hipótesis:** con más positivos muestreados por imagen, la segunda etapa aprende de todos los objetos de las escenas densas y ordena mejor (menos FP con confianza alta).
- **Cambio (un factor):** `rpn_batch_size_per_image` 256 → 512 y `box_batch_size_per_image` 512 → 2048 (fracción de positivos sin cambiar: 0,5 y 0,25). Pasa de 128 a 256 anclas positivas y de 128 a 512 RoIs positivas por imagen.
- **Fundamento:** los valores por defecto vienen de los artículos originales: 256 anclas por imagen en la RPN [R9, §3.1.3] y 128 RoIs por cada 2 imágenes con un 25 % de positivas [R13, §2.3], pensados para VOC/COCO, con pocos objetos por imagen. Diagnóstico (2026-12-16) de EXP-010: a conf 0.001 el recall es de 0,88–0,94 por clase, pero hay 898 k FP (Building 533 k, Small car 230 k, Truck 102 k). El AP lo limita la ordenación (FP con confianza alta), no la cobertura. En train, el 15 % de los tiles tiene > 128 objetos y concentra el 48 % de los objetos; el 18 % de los objetos queda fuera del cupo de 128 RoIs positivas por imagen. Que subir el cupo mejore el AP es una hipótesis empírica.
- **Éxito:** IC 95 % de Δ mAP@50 frente a la base que excluya 0.
- **Resultados** (run `EXP-015_frcnn_samp`, NMS 0,5, conf 0.001):
  - mAP@50 **51,47 %** (+0,48 pp sobre 50,99) · mRecall 72,63 · mPrecision 5,15 · mAcc 7,83. 536 928 detecciones.
  - AP: Small car 78,03 (+1,00) · Bus 50,84 (+2,60) · Truck 15,76 (−0,56) · Building 61,27 (−1,10).
  - 18/18 épocas, mejor época 10, 321 s/época (+55 % frente a EXP-010, por las 2048 RoIs por imagen). El mAP se estanca desde la época 10 (51,4); la val loss no es comparable con la de EXP-010 (cambia el muestreo).
- **Conclusión:** mejora pequeña (+0,48 pp), por debajo de ~1 pp: **no concluyente** con una semilla, y sin IC calculado. Sube Small car y Bus (clases densas o grandes) y baja Building. No se adopta, por un 55 % más de coste sin evidencia.

### EXP-016: anclas 16–256 + entrada 1024 (sobre EXP-010 + NMS 0,5)
- **Fecha:** 2026-12-17 · **Fase:** P9 · **Base:** EXP-010 + NMS 0,5 · **Estado:** ejecutado y validado (1425856, L40S r2n9, 1 h 25 min, COMPLETED, exit 0). IC no calculado
- **Hipótesis:** la mejora de la entrada 1024 (EXP-011: +1,93, IC [+0,88, +3,00] sobre EXP-009) se suma a la de las anclas pequeñas.
- **Cambio (un factor):** `min_size` 1024 en vez de 800.
- **Fundamento:** escala del objeto frente al stride y al ancla [R7, §4.1]. A 1024, un coche de 15 px pasa a unos 24 px y queda cubierto por las anclas de 16 y de 32. Que los dos efectos se sumen es empírico: puede haber solapamiento (ambos atacan lo mismo).
- **Resultados** (run `EXP-016_frcnn_anch16_1024`):
  - mAP@50 **50,57 %** (−0,42 pp) · mRecall 73,42 · mPrecision 5,44 · mAcc 8,63. 493 687 detecciones.
  - AP: Small car 77,14 (+0,11) · Bus 45,01 (−3,23) · Truck 17,00 (+0,68) · Building 63,11 (+0,74).
  - 18/18 épocas, mejor época 12, 281 s/época.
- **Conclusión:** **no suma**. Con anclas de 16 px, subir a 1024 no aporta: los dos cambios atacan lo mismo (el desajuste entre objeto y ancla), y una vez resuelto con las anclas, más resolución no ayuda. Baja Bus (−3,2); a 1024, los buses grandes quedan peor cubiertos por la talla máxima de ancla (256). Hipótesis no confirmada; se descarta.

### EXP-017: aumento con giros aleatorios de 90° (sobre EXP-010 + NMS 0,5)
- **Fecha:** 2026-12-17 · **Fase:** P9 · **Base:** EXP-010 + NMS 0,5 · **Estado:** ejecutado y validado (1425857, L40S r2n10, 1 h 01 min, COMPLETED, exit 0). IC no calculado
- **Hipótesis:** las imágenes cenitales no tienen orientación canónica. Con giros de k·90° (k aleatorio entre 0 y 3) además de los volteos, el entrenamiento ve las 8 orientaciones del grupo diédrico y la clasificación generaliza mejor.
- **Cambio (un factor):** `tv_args.rot90 = True` en el dataset de entrenamiento.
- **Fundamento:** heurística empírica de aumento de datos para imágenes aéreas; no tengo una cita verificada que cuantifique su efecto. La transformación se comprobó en datos sintéticos: las cajas siguen el contenido en los 4 giros y vuelven al origen.
- **Resultados** (run `EXP-017_frcnn_rot90`):
  - mAP@50 **51,51 %** (+0,52 pp) · mRecall 73,14 · mPrecision 4,53 · mAcc 7,65. 556 227 detecciones.
  - AP: Small car 76,16 (−0,87) · Bus 50,03 (+1,79) · Truck 16,23 (−0,09) · Building 63,64 (+1,27).
  - 18/18 épocas, **mejor época 18**, 203 s/época (sin coste extra).
  - **Curvas:** el mAP sigue subiendo al final (50,2 en la ép. 12 → 51,1 en la 14 → 51,5 en la 18) y la val loss baja hasta 0,915 (EXP-010: 0,93). Más aumento de datos regulariza y podría necesitar más épocas.
- **Conclusión:** mejora pequeña (+0,52 pp), **no concluyente** sin IC. Sin coste extra y con curva aún creciente: candidato si hubiera tiempo para entrenar más épocas, pero no cabe en el calendario (cierre el 20/12). Tampoco se adopta.

### EXP-013: inferencia del mejor de dos etapas (umbral de exportación y NMS 0,5), sobre EXP-010
- **Fecha:** 2026-12-14 · **Fase:** P8 · **Base:** EXP-010 · **Estado:** ejecutado y validado: barrido de umbral 1422156 (`debug`, r3n22, 1 min 54 s) y NMS 0,5 en val 1422157 (`debug-gpu`, A100 r2n4, 38 s). Ambos COMPLETED, exit 0. IC de NMS 0,5 pendiente
- **Hipótesis:**
  - (a) Como en EXP-008, subir el umbral de exportación mejora mAcc y mPrecision con poca pérdida de mAP. EXP-010 genera muchas más detecciones que YOLO11s (943 k frente a 499 k a conf 0.001).
  - (b) El NMS de la segunda etapa a 0,5 (valor por defecto de torchvision) en vez de 0,7 elimina duplicados y sube la precisión, pero puede suprimir coches adyacentes en aparcamientos densos.
- **Cambio:** (a) solo el umbral de exportación, sin reentrenar (`tools/infer_sweep.py`); (b) solo `box_nms_thresh` = 0,5 en inferencia (`predict.py --split val --iou 0.5 --tag nms05`).
- **Fundamento:** el mAP solo depende del orden por confianza, mientras que mAcc, mPrecision y mRecall cuentan todas las detecciones exportadas (EXP-008, `det_metrics.py`). La NMS voraz suprime toda caja con IoU > umbral respecto a otra de más confianza [R9, §3.3]; en escenas densas, la elección del umbral es empírica.
- **Resultados:**
  - **(a) Umbral global** (`experiments/infer/EXP-010_frcnn_anch16_sweep.csv`, max_det 1500):

    | conf | mAP@50 | mAcc | mPrec | mRec |
    |---|---|---|---|---|
    | 0,001 | 49,05 | 4,64 | 2,81 | 73,72 |
    | 0,01 | 48,90 | 9,13 | 6,17 | 69,73 |
    | 0,05 | 48,33 | 16,71 | 12,46 | 64,43 |
    | 0,25 | 44,89 | 37,27 | 28,92 | 52,05 |
    | 0,5 | 39,41 | 47,16 | 41,62 | 41,44 |

    - Mismo compromiso que EXP-008, pero a cualquier umbral EXP-010 tiene menos mPrecision que YOLO11s (a conf 0,25: 28,9 frente a 41,2): sus confianzas son más bajas y menos selectivas.
  - **(b) NMS 0,5** (`experiments/infer/EXP-010_frcnn_anch16_nms05_val.json`, conf 0.001):
    - mAP@50 **50,99 %** (+1,94 pp sobre NMS 0,7) · mRecall 72,99 · mPrecision 4,88 · mAcc 8,11. 522 438 detecciones (−45 %).
    - AP: Small car 77,03 (+2,45) · Bus 48,24 (+1,45) · Truck 16,32 (+1,52) · Building 62,37 (+2,33).
- **Conclusión:**
  - (b) **refuta** la hipótesis de que NMS 0,5 suprimiría coches adyacentes. Sube el AP de todas las clases, incluida Small car, y elimina casi la mitad de las detecciones: con 0,7 quedaban muchos duplicados de la segunda etapa (FP que penalizan la curva PR).
  - Supera en estimación puntual a YOLO11s (49,52). Hacen falta los IC frente a EXP-010 y frente a EXP-002 antes de adoptarlo.
  - Nota: el protocolo común de la entrega 1 usaba NMS 0,7 en todos los modelos. En YOLO no se ha probado 0,5.
- **Seguimiento (2026-12-15, enviado con autorización; los 7 trabajos COMPLETED, exit 0):**
  - **IC de NMS 0,5 frente a 0,7** (CMP 1423096, conf 0.01): Δ mAP@50 **+1,83 pp, IC 95 % [+1,60, +2,03]**, P(Δ ≤ 0) = 0,000: **mejora**. Además mAcc +7,51 y mPrec +4,65; mRec −1,38.
  - **Barrido del NMS de la segunda etapa en EXP-010** (val, conf 0.001): 0,4 → 50,81 (409 k det.) · **0,5 → 50,99** (522 k) · 0,6 → 50,57 (696 k) · 0,7 → 49,05 (943 k). Óptimo en 0,5, con una meseta entre 0,4 y 0,6 (±0,4 pp).
  - **YOLO11s con NMS 0,5** (1423102): mAP@50 49,91 (+0,39 sobre su 0,7) · mAcc 12,40 · mPrec 10,40 · mRec 60,92; 333 k detecciones. A YOLO le afecta poco: su NMS ya es por clase y sus duplicados son menos (499 k frente a 943 k detecciones a 0,7).
  - **EXP-010 con NMS 0,5 frente a YOLO11s** (CMP 1423097, YOLO con su NMS 0,7, conf 0.01): Δ +1,43 pp, IC 95 % [−0,23, +2,89], P(Δ ≤ 0) = 0,048: **no concluyente** (el IC roza 0). Frente a YOLO con NMS 0,5 la diferencia puntual es menor (+1,08 pp), así que tampoco sería concluyente.
  - **Umbral global sobre NMS 0,5** (1423098, `EXP-010_frcnn_anch16_nms05_sweep.csv`), en mAP / mAcc / mPrec / mRec:
    - conf 0,001: 50,99 / 8,11 / 4,88 / 72,99;
    - conf 0,01: 50,73 / 16,64 / 10,82 / 68,35;
    - conf 0,05: 49,89 / 28,03 / 19,43 / 63,01;
    - conf 0,25: 45,84 / 45,90 / 34,52 / 51,31;
    - conf 0,4: 42,73 / 49,72 / 41,09 / 45,41.
- **Conclusión de EXP-013:** NMS 0,5 se adopta para el modelo final de dos etapas: **EXP-010 + NMS 0,5**, mAP@50 50,99 en val. Es el mejor mAP@50 de val del proyecto, pero su ventaja sobre YOLO11s no es concluyente con una semilla.

### EXP-014: umbral de exportación por clase (sobre EXP-002 y EXP-010)
- **Fecha:** 2026-12-14 · **Fase:** P8 · **Base:** EXP-002 (YOLO11s) y EXP-010 (mejor de dos etapas), con umbral global · **Estado:** ejecutado y validado (1422158, `debug`, r3n22, 2 min 36 s, exit 0; la forma cerrada coincide con `det_metrics.metrics` en los umbrales elegidos, por el `assert` del script)
- **Motivación:** en el leaderboard, otro equipo tiene mAP@50 45,48, mAcc 51,08, mPrecision 41,03 y mRecall 48,55. Según el barrido de EXP-008 es compatible con un umbral de exportación alto (unos 0,25–0,3) y un modelo algo mejor en ese punto. No usamos su nota para decidir: solo motiva la pregunta. Se decide en val.
- **Hipótesis:** un umbral por clase domina al umbral global. Truck (AP ≈ 0,14) aporta casi solo FP y tolera un umbral más alto que Small car, y la mPrecision y la mRecall son medias macro por clase.
- **Cambio (un factor):** cuatro umbrales, uno por clase, en vez de uno global; mismas detecciones de val guardadas, sin reentrenar.
- **Fundamento:**
  - El umbral óptimo para una métrica que depende de los conteos (F1 y similares) depende de la clase y de su tasa base; con medias macro, conviene optimizarlo por clase [R11].
  - Particularidades de la métrica (leídas en `det_metrics.reference_evaluate`):
    - mAcc es la accuracy global, TP / (TP + FP + FN);
    - mPrecision y mRecall son medias macro sobre las 4 clases más BACKGROUND, y BACKGROUND aporta 0 siempre que haya FN o FP, así que su máximo práctico es 0,8.
- **Método:**
  - Rejilla de 17 umbrales por clase (0,001 a 0,7, más "descartar la clase"), es decir 17⁴ combinaciones, evaluadas en forma cerrada desde conteos por clase y AP truncado. Comprobado igual a `det_metrics.metrics` en datos sintéticos (5 combinaciones, incluida descartar todas) y, en el run real, sobre los umbrales elegidos.
  - Dos objetivos, porque no sabemos con certeza cómo ordena el leaderboard:
    - `mean4`, la media de las 4 métricas;
    - `map_guard`, la media de mAcc, mPrecision y mRecall con mAP ≥ mAP(conf 0.001) − 1 pp.
  - Estimación honesta con validación cruzada de 2 particiones por escena (se ajusta en una mitad y se evalúa en la otra), frente al mejor umbral global con el mismo procedimiento.
- **Criterio:** se adopta para el envío si, en la validación cruzada, el umbral por clase supera al global en el objetivo elegido.
- **Resultados** (`experiments/infer/<run>_classthr.json`; mAP / mAcc / mPrec / mRec; "CV" = media de las 2 particiones por escena, umbrales ajustados en la otra mitad):

  | Run | Objetivo | Umbrales (Small car / Bus / Truck / Building) | Val completo | CV por clase | CV global |
  |---|---|---|---|---|---|
  | EXP-002 | `mean4` | 0,25 / 0,25 / 0,7 / 0,35 | 40,29 / 48,89 / 56,95 / 38,99 | 40,19 / 48,63 / 56,83 / 38,58 (media 46,06) | 43,00 / 46,67 / 41,35 / 43,55 (media 43,64) |
  | EXP-002 | `map_guard` | 0,05 / 0,05 / 0,005 / 0,1 | 48,53 / 30,11 / 22,20 / 58,10 | 48,85 / 31,07 / 21,54 / 58,12 (Acc/Prec/Rec 36,91) | 49,51 / 19,08 / 16,80 / 59,43 (31,77) |
  | EXP-010 | `mean4` | 0,45 / 0,15 / descartar / 0,5 | 40,30 / 46,92 / 50,66 / 42,23 | 40,27 / 46,71 / 50,66 / 42,21 (media 44,96) | 42,30 / 44,67 / 37,38 / 46,48 (media 42,71) |
  | EXP-010 | `map_guard` | 0,15 / 0,01 / 0,01 / 0,15 | 48,10 / 23,55 / 15,55 / 66,74 | 48,47 / 23,39 / 15,27 / 67,41 (35,36) | 48,78 / 16,60 / 12,40 / 65,45 (31,48) |

  - **El umbral por clase gana en la validación cruzada en los dos objetivos y los dos modelos:** +2,4 / +2,3 pp en `mean4` y +5,1 / +3,9 pp en la media de Acc, Prec y Rec con `map_guard`. Las cifras de CV coinciden con las de val completo (diferencia ≤ 1 pp), así que el ajuste de 4 umbrales apenas sobreajusta.
  - **Qué hace:** sube mucho el umbral de Truck (0,7, o descartar la clase en EXP-010). Pierde su AP (≈ 3,5 pp de mAP) pero gana precisión de Truck: con 0 detecciones, `zero_division=1` cuenta la precisión de Truck como 1. Es una particularidad de la métrica del profesor, no una mejora de la detección.
  - Con `map_guard` (−1 pp de mAP como máximo), YOLO11s pasa de mAcc 19,1 a 31,1 y de mPrec 16,8 a 21,5 (CV).
- **Conclusión:** hipótesis confirmada en val. Qué objetivo usar depende de cómo ordene el leaderboard (pregunta abierta al usuario). Si decide el mAP@50, el envío debe ir con conf baja y global. Repetido sobre EXP-010 con NMS 0,5 (1423099, COMPLETED):
  - `mean4`: umbrales 0,35 / 0,15 / descartar / 0,45 → val 42,01 / 50,04 / 52,34 / 43,07.
    - CV por clase 42,30 / 49,57 / 51,90 / 43,44 (media **46,80**), frente al global (0,4) 43,06 / 49,53 / 41,31 / 46,01 (media 44,98).
  - `map_guard`: umbrales 0,1 / 0,005 / 0,01 / 0,1 → val 49,99 / 29,64 / 19,38 / 66,85.
    - CV por clase 50,42 / 30,44 / 19,37 / 66,33 (Acc/Prec/Rec **38,71**), frente al global (0,02) 51,02 / 20,68 / 13,83 / 67,38 (33,96).
  - Con los dos objetivos, EXP-010 + NMS 0,5 con umbral por clase es lo mejor que tenemos en CV: `mean4` 46,80 frente a 46,06 de YOLO11s; `map_guard` 38,71 frente a 36,91, y con más mAP (50,42 frente a 48,85).

### EXP-009: Faster R-CNN R50-FPN v2 (torchvision, COCO), dos etapas
- **Fecha:** 2026-12-14 · **Fase:** P6 · **Base:** EXP-007 (RetinaNet R50-FPN v2) · **Estado:** ejecutado y validado (trabajo 1421503, L40S r2n8, standard-gpu, 1 h 02 min; COMPLETED, exit 0, sin errores en el log). IC validado (CMP 1422026)
- **Hipótesis:** con el mismo backbone, FPN, entrada, calendario e inferencia, pasar de una a dos etapas mejora la detección. La RPN filtra el fondo y la segunda etapa reclasifica y refina cada propuesta con RoIAlign.
- **Cambio (un factor):** el paradigma, de una a dos etapas: `fasterrcnn_resnet50_fpn_v2` en vez de `retinanet_resnet50_fpn_v2`. Mismos 800 px, 18 épocas, batch 8, SGD 0,01 y conf 0.001 / 1500 det. Proposals 2000/3000 y NMS 0,7 (CHG-013).
- **Fundamento:** Faster R-CNN [R9, §3]: RPN con anclas más cabeza Fast R-CNN sobre las propuestas, con muestreo equilibrado de positivos y negativos en la segunda etapa. La receta v2 (BN y cabezas convolucionales) es la de [R10]. RetinaNet resuelve el desbalance con la focal loss [R3, §3–4]. Que dos etapas gane en objetos diminutos y densos es empírico.
- **Resultados** (run `EXP-009_frcnn`, val de 768 tiles, conf 0.001, max_det 1500):
  - mAP@50 **44,17 %** · mRecall 68,62 % · mPrecision 4,14 % · mAcc 5,96 %.
  - AP: Small car 63,81 · Bus 41,39 · Truck 13,45 · Building 58,04. 680 480 detecciones.
  - 18/18 épocas (`max_hours` no actuó), mejor época 16, 204 s/época con la evaluación.
  - **Curvas:** el mAP sube de 35,2 (ép. 2) a 42,7 (ép. 8) y a 44,2 (ép. 16). La val loss toca mínimo hacia la ép. 7–13 (0,944) y sube un poco al final (0,969), mientras la de train sigue bajando: un sobreajuste leve en la pérdida que no se ve en el mAP.
  - La mejor época se elige con val, igual que en EXP-007 (protocolo común; ligero sesgo optimista para todos).
- **Conclusión:** frente a EXP-007, **+12,27 pp** de mAP@50. IC 95 % **[+9,40, +14,25] pp** (Δ +12,11 (bootstrap pareado por imagen, 500 réplicas, `--conf 0.01`, ISS-007; a ese umbral el mAP de cada run baja ≤ 0,2 pp)), P(Δ ≤ 0) = 0,000: **mejora**. La mejora más grande está en Small car (40,0 → 63,8) y en Bus (25,4 → 41,4). Queda 5,35 pp por debajo de YOLO11s (EXP-002). **Hipótesis confirmada.**

### EXP-010: anclas de la RPN 16–256 (sobre EXP-009)
- **Fecha:** 2026-12-14 · **Fase:** P7 · **Base:** EXP-009 · **Estado:** ejecutado y validado (1421504, L40S r2n11, 1 h 03 min, exit 0). IC validado (CMP 1422027; frente a YOLO11s, 1422030)
- **Hipótesis:** anclas a la mitad de tamaño dan más positivos de RPN para coches de 15–20 px y suben el AP de Small car.
- **Cambio (un factor):** `anchor_sizes` [16, 32, 64, 128, 256] en vez de [32, …, 512]. Misma razón de aspecto y mismo número de anclas por posición, así que la cabeza RPN COCO sigue encajando.
- **Fundamento:** umbral de positivo IoU ≥ 0,7 de la RPN [R9, §3.1.2]. Para un coche de 15 px, el IoU con un ancla de 32 es ≈ 0,22 y con una de 16, ≈ 0,88 (DEC-007). P2 (stride 4) admite anclas de 16 px [R7, §4.1].
- **Resultados** (run `EXP-010_frcnn_anch16`):
  - mAP@50 **49,05 %** · mRecall 73,72 % · mPrecision 2,81 % · mAcc 4,63 %.
  - AP: Small car **74,58** · Bus 46,79 · Truck 14,80 · Building 60,04. 943 402 detecciones.
  - 18/18 épocas, mejor época 14, 208 s/época.
  - **Curvas:** arranca mucho más alto (42,5 en la ép. 2, frente a 35,2 en EXP-009) y se aplana desde la ép. 10–14 (48,6–49,1). La val loss queda en 0,92–0,93, por debajo de EXP-009.
- **Conclusión:** **+4,88 pp** sobre EXP-009. IC 95 % **[+3,50, +5,96] pp** (Δ +4,89 (bootstrap pareado por imagen, 500 réplicas, `--conf 0.01`, ISS-007; a ese umbral el mAP de cada run baja ≤ 0,2 pp)): **mejora**. Casi todo viene de Small car (+10,8 pp); las demás clases suben entre 1,4 y 5,4 pp. La hipótesis se confirma en el AP.
  - El recall sube, pero la mPrecision y la mAcc bajan: hay más detecciones (943 k frente a 680 k) con conf 0.001, así que importará el umbral de exportación (EXP-013).
  - **Frente a YOLO11s** (EXP-002, CMP 1422030, conf 0.01): Δ (YOLO − EXP-010) +0,40 pp, IC 95 % **[−1,10, +1,96]**, P(Δ ≤ 0) = 0,318: **no concluyente, empate estadístico** en mAP@50. A conf 0.01, YOLO11s tiene más mPrecision (13,73 frente a 6,17) y mAcc (15,60 frente a 9,13), y EXP-010 más mRecall (69,73 frente a 60,13).
  - Es el **mejor de dos etapas** y la base de EXP-013.

### EXP-011: entrada 1024 (sobre EXP-009)
- **Fecha:** 2026-12-14 · **Fase:** P7 · **Base:** EXP-009 · **Estado:** ejecutado y validado (1421505, L40S r2n11, 1 h 27 min, exit 0). IC validado (CMP 1422028)
- **Hipótesis:** al reescalar más (×1,6 en vez de ×1,25), los objetos pequeños ocupan más píxeles en P2 y P3 y casan mejor con las anclas de 32 px.
- **Cambio (un factor):** `min_size` 1024 en vez de 800.
- **Fundamento:** la escala del objeto respecto al stride y al ancla determina qué nivel de la FPN lo detecta [R7, §4.1]. Ampliar la entrada es la alternativa a reducir las anclas: a 1024, un coche de 15 px pasa a unos 24 px, con IoU ≈ 0,56 frente a un ancla de 32. La magnitud de la mejora es empírica.
- **Resultados** (run `EXP-011_frcnn_1024`):
  - mAP@50 **46,11 %** · mRecall 71,15 % · mPrecision 4,09 % · mAcc 5,90 %.
  - AP: Small car 66,38 · Bus 44,13 · Truck 14,25 · Building 59,67.
  - 18/18 épocas (el tope de 1,9 h no actuó; el riesgo de CHG-013 no se materializó), mejor época 18, 287 s/época (+41 % frente a EXP-009).
  - **Curvas:** el mAP sigue subiendo en la última época (45,3 → 46,1) y la val loss sube un poco desde la ép. 11 (0,912 → 0,946).
- **Conclusión:** **+1,94 pp** sobre EXP-009. IC 95 % **[+0,88, +3,00] pp** (Δ +1,93 (bootstrap pareado por imagen, 500 réplicas, `--conf 0.01`, ISS-007; a ese umbral el mAP de cada run baja ≤ 0,2 pp)): **mejora**, con un 41 % más de coste. Aprovecha menos que reducir las anclas (+4,88 pp). Coherente con el argumento de IoU: a 1024 el coche típico sigue lejos del ancla de 32. No se combina con EXP-010 en esta entrega por presupuesto (IDEA si sobra tiempo).

### EXP-012: backbone MobileNetV3-Large-FPN (sobre EXP-009)
- **Fecha:** 2026-12-14 · **Fase:** P7 · **Base:** EXP-009 · **Estado:** ejecutado y validado (1421506, L40S r2n8, 24 min, exit 0). IC validado (CMP 1422029)
- **Hipótesis:** un backbone ligero reduce mucho el coste a cambio de algo de precisión (compromiso velocidad/precisión).
- **Cambio:** `fasterrcnn_mobilenet_v3_large_fpn` COCO en vez de R50-FPN v2.
  - **No es un único factor:** el builder de torchvision fija también su FPN y sus anclas. Su FPN solo devuelve las **dos últimas etapas** de MobileNetV3 (stride 16 y 32) más un nivel de pooling, según `torchvision/models/detection/backbone_utils.py::_mobilenet_extractor`, `returned_layers = [num_stages-2, num_stages-1]`. Usa 5 tamaños de 32–512 en cada nivel.
  - Todo va ligado a la elección del backbone en la API de torchvision.
- **Fundamento:** la FPN con P2 de stride 4 es la que da resolución a los objetos pequeños [R7, §4.1]. Sin P2 ni P3, un coche de unos 19 px (tras el ×1,25) ocupa algo más de 1 celda de stride 16. La hipótesis del compromiso velocidad/precisión es empírica.
- **Resultados** (run `EXP-012_frcnn_mbv3`):
  - mAP@50 **18,57 %** · mRecall 48,90 % · mPrecision 1,66 % · mAcc 3,09 %.
  - AP: Small car **9,71** · Bus 15,84 · Truck 2,31 · Building 46,40.
  - 18/18 épocas, mejor época 18, 80 s/época (2,6 veces más rápido que EXP-009).
  - **Curvas:** el mAP sigue subiendo lento al final (17,4 → 18,6) y la val loss baja hasta 1,01. Es underfitting y falta de resolución, no sobreajuste.
- **Conclusión:** **−25,61 pp** frente a EXP-009. IC 95 % **[−27,69, −23,44] pp** (Δ −25,48 (bootstrap pareado por imagen, 500 réplicas, `--conf 0.01`, ISS-007; a ese umbral el mAP de cada run baja ≤ 0,2 pp)): **empeora**. El hundimiento es casi todo en las clases pequeñas: Small car pierde 54 pp, mientras que Building (cajas grandes) solo pierde 11,6. Es lo esperado sin niveles finos en la FPN.
  - Se descarta: la ganancia de velocidad no compensa. Un MobileNet con un nivel de stride 8 exigiría construir la FPN a mano, fuera del alcance de DEC-007.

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

### CHG-013: Faster R-CNN (dos etapas) en `tv_detectors.py` y experimentos de la entrega 2 (2026-12-14)
- **`tv_detectors.build`:** nuevas ramas `fasterrcnn_r50_fpn_v2` y `fasterrcnn_mbv3_fpn` (pesos COCO de torchvision; `FastRCNNPredictor` para 4+1 clases). `train`, `_val_loss` y `predict` no cambian: ya sumaban el dict de pérdidas (RPN: objectness + box; cabeza: clasificador + box).
  - **Proposals:** 2000 en train y 3000 en test (por defecto, 2000 y 1000). Un tile llega a 1029 objetos y exportamos hasta 1500 detecciones; con 1000 proposals, los tiles más densos no podrían alcanzar el recall completo.
  - **Inferencia común:** `box_score_thresh` 0.001, `box_nms_thresh` 0,7 y `box_detections_per_img` 1500, igual que en la entrega 1. `rpn_score_thresh` 0,0 en las dos variantes (el builder de MobileNet trae 0,05 por defecto).
  - **`tv_args.anchor_sizes`:** sustituye el `AnchorGenerator` de la RPN después de construir el modelo (el builder v2 ya fija el suyo). Mantiene una talla por nivel FPN y las mismas 3 relaciones de aspecto, así que la cabeza RPN preentrenada sigue encajando.
  - **Comprobado en el nodo de acceso** (solo construcción, sin forward): anclas, proposals, detecciones, NMS, `min_size` y 5 salidas de clase, como se esperaba en las 4 variantes. MobileNet usa su propio esquema de anclas (5 tallas en cada uno de 3 niveles); va ligado al backbone.
- **`predict.py --split val --tag`:** variante de inferencia sobre val sin reentrenar (EXP-013). Escribe `preds/<run>_<tag>_val.npz` y `experiments/infer/<run>_<tag>_val.json`.
- **Otros:** `plot_utils.input_size` (800 para las dos variantes), `build_results.MODEL_NAMES` y `tools/fetch_weights.py`, que ha descargado en `cache/torch` los dos pesos nuevos (175 MB y 78 MB).
- **`sweep.py`:** base `FRCNN` = calendario de EXP-007 (18 épocas, batch 8, SGD 0,01, `max_hours` 1,9). Runs: `smoke_frcnn`, `smoke_frcnn1024` (memoria a 1024), `exp009`–`exp012`.
- **Enviados con autorización (14/12, 00:20):** smoke 1421502 (`debug-gpu`, 6 CPU × 6 GB, 15 min, `smoke_frcnn smoke_frcnn1024`); EXP-009/010/011/012 = 1421503/4/5/6 (`standard-gpu`, 1 GPU, 12 CPU, 48 GB, 2:15).
- **Smoke validado** (1421502, COMPLETED en 2 min 22 s, `debug-gpu`, r2n6): 5 % de train, 1 época, sin errores ni OOM. Pérdidas finitas (RPN objectness + box, clasificador + box); val npz y filas en `experiments.csv` escritas.
  - 800 px: 16,2 s/época de train en el 5 %, val mAP@50 0,121 (`SMOKE_frcnn`).
  - 1024 px: 19,3 s/época (`SMOKE_frcnn1024`, la memoria cabe con batch 8).
  - **Estimación lineal** (cota alta, porque incluye el arranque de los workers): unos 320 s/época a 800 y unos 390 s a 1024. A 1024 las 18 épocas podrían no caber en `max_hours` 1,9; si el tope actúa, EXP-011 tendrá menos épocas que EXP-009 y quedará anotado en `actual_epochs`.
- **Cola (14/12, 00:14):** `standard-gpu-centos` está INACTIVE (solo r2n1). Con `--test-only`, EXP-009 en `standard-gpu` arrancaría el 15/12 a las 18:17 (peor caso) y el smoke en `debug-gpu` hoy a las 03:27.

### CHG-035: el informe final no cita IDs de la bitácora (2026-12-29, DEC-014)
- **Qué:**
  - **Texto** (`reports/delivery_final/drafts/`): se quitan las 22 citas a IDs (EXP, DEC, ISS) de las secciones.
    - Donde el ID era la única referencia a una evidencia que está en el propio informe, pasa a una referencia cruzada: el diagnóstico de errores de la fase 3 (`sec:det3`) y el truncamiento del export (`sec:det-final`).
    - La frase del protocolo que explicaba los identificadores dice ahora que todo quedó registrado en una bitácora por proyecto.
  - **`scripts/build_results.py`:** nueva opción `hide_logbook_ids` de `delivery.yaml`, activada solo en la entrega final.
    - `models.tex` pierde la columna EXP.
    - Las tablas importadas pierden los IDs de sus celdas (`strip_ids`): «… (EXP-030, EXP-031)» queda en «…», y «(paciencia …; EXP-021, EXP-028)» queda en «(paciencia …)». Si queda alguno, avisa.
    - Los avisos de esta compilación son de tablas importadas que el informe no usa (`*-baseline_vs_final`, `*-baseline_summary`, `det12-models`).
  - **`scripts/check_bundle.py`** (`check_logbook_ids`) y **`project_paths.hide_logbook_ids`:** con la opción activa, un ID en el texto de las secciones o en una tabla de `\safetable` es un error. Los comentarios no cuentan.
  - **Figuras:** se quedan como están, con sus etiquetas y pies, porque se reutilizan de las entregas (indicación del usuario).
- **Por qué:** petición del usuario (2026-12-29). Los lectores del informe no tienen la bitácora, así que los IDs no les dicen nada. Es un cambio de presentación, sin efecto en ninguna cifra.
- **Comprobado:**
  - `make results/sections/check D=final`: 0 errores y 0 avisos; ~5724 palabras y ~20,8 páginas estimadas;
  - las 6 tablas que usa el informe no tienen IDs;
  - prueba de `check_logbook_ids` con un fichero de ejemplo: detecta el ID del texto y el de la tabla, e ignora el del comentario;
  - `reports/overleaf_project.zip` regenerado.

### CHG-034: notebooks de entrega sin referencias a la bitácora (2026-12-29, DEC-014)
- **Qué:** los 8 notebooks de la entrega final dejan de citar IDs de la bitácora (EXP, CHG, ISS, DEC, IDEA) y `LOGBOOK.md` en el texto, los comentarios, los títulos y los mensajes. Cada decisión se explica en el propio notebook.
  - **`xview_detection_final.ipynb`** (aún sin ejecutar, trabajo 1442482):
    - se quita `EXP_ID`, que ninguna celda usaba;
    - `MEMBERS` pasa a ser `{nombre: clave de sweep.RUNS}` (`Faster R-CNN`, `YOLO11s-1024`, `YOLO11m-1024`, `YOLO11l-1024`), y los mensajes y los títulos de las curvas usan ese nombre;
    - la tabla de miembros usa los mismos nombres;
    - al final se añade un «Summary of the experiments» de la fase 3: diagnóstico de errores, pruebas de un factor, rescoring, ensembles y umbral, con las cifras de EXP-018..036;
    - los comentarios ya no presentan mAP@50 como «la métrica del ranking».
  - **Detección, fases 1 y 2** (`final_delivery/notebooks/`, ya ejecutados):
    - cambian el texto y los comentarios, y «delivery N» pasa a «phase N»;
    - al final se añade un «Summary of the experiments» con la comparación de la fase. En la fase 1: SSD, RetinaNet y YOLO11n/s. En la fase 2: el cambio de una a dos etapas, las anclas, la entrada de 1024 px, el NMS y la TTA, con sus IC;
    - las salidas no se tocan.
  - **Reconocimiento, fases 1-5:** ver CHG-055 de `../image-recognition`. En las copias ya ejecutadas solo cambian las etiquetas de la tabla estática de resumen, en el código y en su salida, con las mismas cadenas.
  - **Lo que se mantiene:**
    - los nombres de los runs y las claves de `sweep.RUNS` que localizan los ficheros guardados (pesos, historiales, zips);
    - en los notebooks ya ejecutados, `EXP_ID` y las salidas que imprimen el nombre del run, porque cambiarlos exigiría reescribir salidas registradas.
- **Por qué:** petición del usuario (2026-12-29). Los notebooks se entregan a lectores sin acceso a la bitácora y deben leerse como una historia autocontenida. No tiene fundamento teórico: es un cambio de presentación, sin efecto en los modelos ni en las cifras.
- **Comprobado:**
  - todas las celdas de código de los 8 notebooks compilan;
  - en el nodo de acceso se ejecutaron las celdas 2, 3, 6 y 7 de `xview_detection_final.ipynb`, que son ligeras: configuración, historiales y curvas. Los nombres y los títulos salen bien.

### CHG-033: informe final de las dos competiciones y carpeta `final_delivery/` (2026-12-29, DEC-014)
- **Qué:**
  - `reports/delivery_final/`:
    - `delivery.yaml`: solo informe (`documents: [report]`, `report_pages: [20, 27]`). Importa los datos de las entregas de reconocimiento (`rec1`, `rec2`, `rec34`) y de la entrega 2 de detección (`det12`), y define:
      - modelos y comparaciones de la fase 3;
      - `json_values` de EXP-028, EXP-036, la validación cruzada de reconocimiento (`rec5-*`) y el uso de Magerit (`hpc-*`);
      - `constants` con su fuente (notas de Codabench de reconocimiento, EXP-018, EXP-078/079/082, ISS-010).
    - `figure_specs.yaml`: 10 figuras nuevas, 7 de la fase 3 de detección (`det3-*`) y 3 de la fase 5 de reconocimiento (`rec5-*`). Las demás se importan con prefijo.
    - `drafts/report_01..07`: texto nuevo, con los informes intermedios como base y no como plantilla (indicación del usuario). Las secciones son:
      - resumen;
      - protocolo común;
      - reconocimiento, fases 1-5;
      - detección, fases 1-3, con el umbral de exportación (EXP-036) e ISS-010;
      - modelo final y uso de CeSViMa;
      - conclusiones y bibliografía unificada;
      - apéndice con las tablas completas.
  - `reports/overleaf/delivery_final_report.tex`: documento principal escrito a mano, con 7 secciones, índice y apéndice. `write_main` no lo sobrescribe.
  - `final_delivery/notebooks/`: los 5 notebooks ya entregados (fases 1-3 de reconocimiento, sacados de sus etiquetas de git, y fases 1-2 de detección), más `README.md` con la correspondencia fase → notebook → EXP → nota.
- **Por qué:** DEC-014.
  - La fase 5 de reconocimiento no tiene entrega propia. En lugar de crear una `delivery_05` en ese proyecto, como preveía el plan, sus cifras y figuras se leen directamente de `../image-recognition/experiments/` en solo lectura (`json_values`, `forest`, `matrix`, `keras_curves`): una entrega que nadie iba a presentar no aporta nada.
- **Comprobado:**
  - `make check D=final`: 0 errores y 0 avisos; ~5748 palabras, 26 figuras y 8 tablas, unas 20,9 páginas estimadas.
  - Todas las claves `\res{}` del texto están definidas.
  - Figuras nuevas revisadas como imagen (trabajos 1442486, 1442487 y 1442507).
- **Añadido el 2026-12-29:** las notas de Codabench de las fases 1 y 2 de reconocimiento, dadas por el usuario: 53,23 % y 55,26 % de *accuracy* (`constants` `rec-test-d1`/`d2`). Se registran en EXP-010 y EXP-021 de la bitácora de reconocimiento.
  - Rellenan el Cuadro 1 (`tab:phases`), que ya no necesita la nota al pie, y el README.
  - En la fase 2 se añaden dos frases: el test de las fases 1 y 2 queda claramente por debajo de la validación (unos 8-9 pp), mientras que desde la fase 3 la diferencia es ≤ 1 pp. La causa no se diagnostica (DEC-020 de reconocimiento).
- **Pendiente:**
  - compilar en Overleaf, porque no hay LaTeX local;
  - los notebooks de las fases 4 y 5 de reconocimiento. Sus trabajos 1442483-84 fallaron por el `.venv` (ISS-027 de reconocimiento) y se relanzaron como 1444434-35;
  - el de la fase 3 de detección ya está validado (CHG-031).

### CHG-032: el pipeline del informe admite una entrega que importa otras (2026-12-29, DEC-014)
- **`scripts/build_results.py`:**
  - `imports`: copia en solo lectura las macros `res@` y las tablas de una entrega anterior, también del otro proyecto, con un prefijo (`rec1-…`).
  - `json_values`: un valor de cualquier JSON de `experiments/` de los dos proyectos, con `scale`, `digits` y `kind` (`num`, `thousands` o `str`).
  - `constants`: cifras que no están en ningún JSON, con `source` obligatorio, y `kind: thousands`.
  - `labels`: nombre y EXP de cada fila de las tablas de modelos (antes, todos los ensembles salían como «YOLO11s + Faster R-CNN, IDEA-004»).
  - `MODEL_NAMES` incluye YOLO11l y RT-DETR-L.
  - `\DeliveryNumber` admite texto (`final`).
- **`scripts/build_figures.py`:**
  - importa las figuras y los pies de otra entrega, con prefijo;
  - tipos nuevos: `forest` (diferencias con su IC, leídas de JSON de comparación), `keras_curves` (pérdida y accuracy de un historial de Keras) y `matrix` (matriz de confusión guardada en JSON).
- **`scripts/project_paths.py`:**
  - `kinds()` (documentos de la entrega) y `report_pages()`;
  - `check_bundle.py` y `draft_sections.py` los usan: la paridad informe/slides solo se comprueba si hay los dos documentos, y el rango de páginas es el de cada entrega.
- **`plot_utils.plot_class_ap`:** con más de 4 modelos, la leyenda ocupa dos filas y tapaba la marca 1,0 del eje. Ahora el margen superior es ×1,35 y no hay marcas por encima de 1.
- **Fundamento:** ingeniería, sin base teórica. La regla de que ninguna cifra del informe se escribe a mano exige que todo valor tenga una fuente rastreable; el *forest plot* es la representación habitual de varias diferencias con su IC.
- **Regresión:** `check_bundle` sobre `delivery_02` daba 0 errores y 0 avisos con los cambios de los scripts. `delivery_02` no se ha regenerado con el cambio de `plot_utils`.

### CHG-031: notebook de la fase 3, `xview_detection_final.ipynb` (2026-12-29, DEC-014)
- **Qué:** notebook del modelo final (DEC-013), con la estructura del del profesor y la de los de las fases 1 y 2. `EXP_ID = 'EXP-028'`.
  - Sus 4 miembros son `sweep.RUNS` `exp017b`, `exp005`, `exp030` y `exp033`. Con `RETRAIN = True` se entrenan con `train_det.run`.
  - Por defecto reutiliza los runs terminados (pesos e historial) y recalcula en la GPU:
    - predicción de val y test de cada miembro con NMS 0,5 y TTA (`predict_yolo` / `tv_detectors.predict`);
    - fusión con `fusion.fuse` (IoU 0,5, pesos 1, como `tools/ensemble.py`);
    - métricas del profesor (`det_metrics`), matriz de confusión con BACKGROUND, curvas PR, barrido de umbral y ejemplos;
    - `prediction.zip` en `submissions/notebook_final/` con `to_submission` (redondeo, CHG-029), verificado con `tools/check_submission.py` y comparado con el zip enviado.
- **Por qué:** el enunciado pide un notebook por fase con la implementación y los resultados del mejor modelo. Reentrenar los 4 miembros (unas 10 h de GPU) no aporta nada a la reproducción, porque el código de entrenamiento queda en el notebook tras el flag (decisión del usuario, DEC-014).
- **Ejecución:** trabajo 1442482 (`standard-gpu`, L40S). **Criterio:** reproducir val 59,03 y un zip equivalente al enviado.
- **Resultado** (trabajo 1442482: COMPLETED en 8 min, exit 0). Validado en las salidas del notebook y comparando los zips:
  - **val:** mAP@50 **59,04** (59,039), mAcc 8,20, mRec 73,56 y mPrec 5,41, con 540 509 detecciones. La referencia (EXP-028 §5.4) daba 59,04 con 540 519: hay 10 cajas menos, sin efecto con dos decimales. La causa no se ha investigado; pueden ser el no determinismo de la GPU o el driver nuevo (ISS-027 de reconocimiento).
  - **Miembros con TTA:** Faster R-CNN 55,31; YOLO11s-1024 54,41; YOLO11m-1024 55,15; YOLO11l-1024 55,78.
  - **Test:** 852 tiles y 630 624 detecciones, las mismas en cada imagen que el zip enviado (`ens_final_f17b_y5_y30_y33`). `check_submission.py` da OK.
    - Caja a caja, 15 de las 630 624 cajas se desplazan 1 px y las confianzas difieren como mucho 1,2·10⁻⁷ (la precisión de float32). Es compatible con pequeñas diferencias de coma flotante antes del redondeo. Es el mismo envío.
  - Copiado a `final_delivery/notebooks/detection_phase3_final.ipynb`.

### CHG-030: `scripts/cesvima_usage.py`, uso de Magerit desde la contabilidad de SLURM (2026-12-29, DEC-014)
- **Qué:** lee `sacct -X` del usuario (una línea por asignación) y atribuye cada trabajo a un proyecto por su directorio de trabajo.
  - Calcula por proyecto y partición: trabajos y estados, horas de GPU por tipo (duración × GPU asignadas), horas-núcleo de CPU, espera en cola (inicio − envío: mediana, p90 y máximo) y el trabajo más largo.
  - Salida: `experiments/cesvima/{usage.json,jobs.csv}`.
  - Es una consulta ligera a la contabilidad, sin cómputo, así que puede ir en el nodo de acceso.
- **Por qué:** el enunciado pide opinión sobre el uso de CeSViMa. Las cifras deben salir de la contabilidad y no de memoria.
- **Primera ejecución** (hasta 2026-12-29 00:00):
  - reconocimiento: 116 trabajos, 190,5 h de GPU (A100 107,8; L40S 82,6), espera en `standard-gpu` con mediana 0,01 h y máximo 28,5 h;
  - detección: 167 trabajos, 43,1 h de GPU (L40S 41,0), mediana 3,1 h y máximo 11,6 h.
  - Los entrenamientos de detección tenían un presupuesto fijo de ~2-3,4 h (DEC-005), lo que explica la cifra menor.

### CHG-029: `to_submission` redondea las coordenadas y descarta cajas de área 0 (2026-12-22)
- Coordenadas con `np.round` en lugar de `int()`. Siguen siendo enteros, como en la celda 23.
- Se descartan las cajas con ancho o alto 0 tras redondear; `num_objects` cuenta solo las escritas.
- Efecto en val: −0,01 pp frente a no convertir (antes −0,63; ISS-010). Afecta a `predict.py`, `tools/ensemble.py` y a los notebooks, que usan `to_submission`.

### CHG-028: `tools/check_submission.py`, verificación independiente del envío (2026-12-22)
- Comprueba un `prediction.zip`:
  - estructura (solo `prediction.json`, claves de la celda 23 del notebook del profesor);
  - las 852 imágenes de test, cada una una vez;
  - `image_id` conocidos y clases válidas;
  - bbox finitas, ordenadas y dentro del tile (±1 px);
  - confianza como cadena finita en [0, 1];
  - como mucho 1500 detecciones por imagen.
- Sale con código 1 si falla algo.
- Validado con el envío de la entrega 2 (`EXP-010_nms05_tta`: 852 imágenes, 843 014 detecciones, conf mínima 0,001, OK).

### CHG-027: `tools/exp028.py`, selección final con ablación y bootstrap por escenas (2026-12-22)
- Construye en proceso los ensembles sin un miembro (`fusion.fuse`, pesos 1, IoU 0,5) y carga las demás variantes desde `preds/`.
- Bootstrap pareado por escenas y jackknife por escena, paralelizados con `multiprocessing`.
- Salidas: `experiments/exp028/{variants.csv,pairs.csv,summary.json}`.

### CHG-026: `tools/exp024.py`, rescoring con características de otros detectores (2026-12-22)
- Reutiliza de `tools/exp021.py`: `candidates` (S3), `labels_of`, `rescored`, la configuración de LightGBM y las mismas 5 particiones por escena (semilla 0).
- **Nuevo:**
  - `member_feats` (IoU y confianzas de cada detector miembro frente a cada candidato, `torchvision.ops.box_iou`);
  - `context` (el contexto de S3 para cajas ya exportadas, sin características de vistas);
  - `--target frcnn|ens`;
  - comparación por pares de conjuntos (Δ por partición).
- **Salidas:** `experiments/exp024/<target>/` y `preds/<stem>_e24<set>_val.npz`, utilizables con `tools/compare.py`.

### CHG-025: minería de negativos difíciles (`tools/hard_negatives.py`, `predict.py --split train`, `exp025`) (2026-12-21)
- `predict.py --split train`: predice los 6838 tiles de train y guarda `preds/<run>_train.npz`, sin métricas ni submission (ISS-009).
- `tools/hard_negatives.py` (CPU):
  - cuenta los FP de fondo de las clases pedidas (por defecto Truck y Building, conf ≥ 0,25, IoU < 0,1 con toda caja real, `det_metrics._iou_matrix`);
  - selecciona el `--top-frac` de tiles por suma de scores y les da `--copies` copias extra;
  - crea `cache/yolo/images/train_hn/` y `labels/train_hn/` (symlinks; las copias se llaman `<stem>__hnK`) y `cache/yolo/xview_det_hn.yaml`. Así no se toca `train/` ni su caché de etiquetas de Ultralytics;
  - escribe `experiments/hard_negatives/<base>.json`: selección, FP por clase y la misma tasa en val, para medir el sesgo de predecir sobre train.
- `sweep.py`: `exp025` (base EXP-030 con `data='xview_det_hn.yaml'`).

### CHG-024: soporte de RT-DETR en `train_det.py`, `sweep.py` y pesos (2026-12-21)
- `train_det._ul_class(name)`: elige `ultralytics.RTDETR` si el modelo o la ruta de los pesos contiene `rtdetr`, y `YOLO` en otro caso. Lo usan `train_yolo` y `predict_yolo` (y, por tanto, `predict.py`).
  - Motivo: RT-DETR no usa NMS y tiene su propio predictor y validador. Cargado con `YOLO()`, se aplicaría el posprocesado de YOLO a las salidas del decoder.
  - Los runs YOLO no cambian.
- `sweep.py`: `smoke_rtdetr` (5 % de train, 2 épocas, 1024) y `exp035`.
- `cache/weights/rtdetr-l.pt` (63 MB), descargado con `tools/fetch_weights.py rtdetr-l.pt` en el nodo de acceso (solo descarga).

### CHG-023: `sweep.py` y pesos para EXP-033/034 (2026-12-21)
- `exp033` (YOLO11l a 1024 con giros, batch 8, `time` 3,4), `exp030s1` y `exp032s1` (semilla 1).
- `cache/weights/yolo11l.pt` (49 MB), descargado con `tools/fetch_weights.py yolo11l.pt` en el nodo de acceso.

### CHG-022: giros de 90° para YOLO (`train_det.RandomTranspose`) (2026-12-19)
- **Qué:**
  - nueva clave `yolo_transpose` (p, por defecto 0, así que los runs anteriores no cambian);
  - `train_yolo` añade, al final de las transformaciones de entrenamiento de Ultralytics, una transposición aleatoria (intercambia x e y en la imagen, las cajas, los segmentos y los puntos clave).
  - Se engancha sustituyendo `ultralytics.data.dataset.v8_transforms`, que también se reconstruye en `close_mosaic`. Val y predicción no la usan.
- **Por qué:**
  - los volteos `fliplr` y `flipud` (0,5, ya por defecto) solo dan los 4 elementos de D4 que conservan los ejes;
  - con la transposición se obtiene el grupo completo, es decir, giros aleatorios de 90°, el análogo de `rot90` en Faster R-CNN (EXP-017b: +2,39 pp a 36 épocas);
  - `degrees` de Ultralytics rota en continuo y agranda las cajas alineadas a los ejes.
  - Fundamento: heurística de aumento para vista cenital, sin cita verificada (como en EXP-017).
- **Comprobado** en el nodo de acceso con datos sintéticos: con un rectángulo en x 10–40, y 60–70, tras transponer el contenido queda en x 60–70, y 10–40, y la caja coincide, tanto en xyxy absoluto como en xywh normalizado. El parche se aplica y se deshace.
- **Smoke `smoke_rot90`** (1428401, `debug-gpu`, COMPLETED en 1 min 17 s, exit 0): sin errores en el entrenamiento ni en `close_mosaic`. En `runs/SMOKE_yolo11n_rot90/train_batch0.jpg` las cajas siguen a los objetos, y en algunos tiles el relleno negro aparece transpuesto (a la derecha en vez de abajo), así que la transformación actúa.

### CHG-021: `sweep.py`, EXP-030 (2026-12-19)
- **`exp030`:** YOLO11m a 1024, sin caché en RAM y con `time` 2,6.
- **Error evitado:** se definió también `exp031` (`flipud` 0,5, como análogo en YOLO de los giros de EXP-017b) y se envió (1428368). Al revisar la configuración resuelta se vio que `flipud` 0,5 **ya es el valor por defecto** del proyecto (`train_det.DEFAULT_CFG`, desde la entrega 1), así que el run habría repetido EXP-002.
  - Se canceló a los 6 s, antes de entrenar, y se quitó la definición.
  - YOLO ya entrena con volteos horizontales y verticales, que incluyen el giro de 180°. Los giros de 90° no tienen equivalente directo en Ultralytics: `degrees` es una rotación continua.

### CHG-020: herramientas de la entrega 3 (2026-12-19)
- **`fusion.group_features` y `fusion.cut`:** todos los grupos de `fuse()` antes del corte, con la suma de miembros, el máximo por vista y la IoU media entre las mejores cajas de cada vista. Puntuando con Σ/8 y aplicando `cut` se reproduce `fuse()` (comprobado en 4 imágenes y en val completo).
- **`tools/exp019.py`** (EXP-019/020): variantes de puntuación con los grupos fijos, CV de 2 particiones por escena (las de EXP-014) y npz para `compare.py`.
- **`tools/exp021.py`** (EXP-021), rescoring con LightGBM:
  - 3 conjuntos acumulativos de características;
  - 5 particiones por escena con parada temprana dentro del entrenamiento;
  - monotonía en la confianza del detector y desempate por la del control;
  - métrica principal: Δ medio por partición.
  - Motivo de esto último: al mezclar en un ranking las predicciones fuera de muestra de 5 modelos con calibraciones distintas, se reordenan detecciones entre escenas. En la prueba con 100 tiles, el conjunto 1 daba −1,95 pp agregado y 0,00 por partición.
- **`tools/exp022.py`** (EXP-022): cobertura por objeto de dos modelos a igual presupuesto de cajas.
- **`sweep.py`:** `exp005` (YOLO11s a 1024, sin caché en RAM) y `exp017b`/`exp017c` (36 épocas con y sin giros; `max_hours` 2,6).
- **`requirements.txt`:** `lightgbm==4.7.0`, instalado en el venv desde el nodo de acceso (`TMPDIR` en SCRATCH, `pip cache purge`).
- **Autorización:** desde el 2026-12-19, el usuario permite lanzar los experimentos del plan de la entrega 3 sin pedir permiso por cada trabajo.

### CHG-019: `tools/exp018.py` y `fusion.fuse_groups` (2026-12-19)
- **`fusion.fuse_groups`:** la misma fusión que `fuse()` con pesos iguales (TTA), pero devuelve además, por caja fusionada, k (vistas distintas), n (miembros) y la confianza media por vista, y para cada miembro, la caja fusionada a la que va.
  - Comprobada idéntica a `fuse()` en 5 imágenes reales (etiquetas iguales, scores y cajas `allclose`) y en val completo (mismo mAP y mismo número de detecciones).
  - Los miembros sin asignar son los de grupos con Σ/8 < 0,001, que se descartan.
- **`tools/exp018.py`:** diagnóstico de EXP-018 (ranking, taxonomía TIDE [R14], impacto reevaluando desde cero, auditoría de la TTA y figuras). Admite `--stems` y `--limit` para ejecutarse por partes en `debug`. El mAP de su emparejamiento se compara con `det_metrics` mediante un `assert`.

### CHG-018: predicciones por vista de la TTA y tiempo de inferencia (2026-12-19)
- **`tv_detectors.predict(..., views_out=None)`:** con TTA, rellena `{tile: (cajas, scores, etiquetas, vista)}` con las detecciones de cada una de las 8 vistas **antes** de fusionar, ya devueltas al marco del tile. Cada vista ya trae su propio NMS, conf 0,001 y máximo de 1500.
- **`predict.py --save-views`:** guarda `preds/<run>_<tag>_views_<split>.npz` (formato de `save_dets` más un array `view`, índice de `fusion.VIEWS`). Mide además los ms/tile, con la carga del modelo y de los datos incluida, y la GPU, y los escribe en `experiments/infer/<run>_<tag>_val.json`.
- **Comprobado en el nodo de acceso:** ida y vuelta de `save_view_dets` con datos sintéticos (tiles vacíos incluidos). Sin efecto en las detecciones fusionadas.
- Para EXP-018 (auditoría de TTA) y EXP-019/020 (fusión), que así se pueden hacer en CPU sin repetir la inferencia.

### CHG-017: informe y slides de la entrega 2 y notebook `xview_detection_d2.ipynb` (2026-12-18)
- **Pipeline del informe:**
  - `plot_utils.run_rows()` junta las filas de `experiments.csv` y pseudo-filas de `experiments/infer/*_val.json`. Así, las variantes de inferencia (NMS, TTA) y los ensembles entran en tablas y figuras sin reentrenar. Cada variante copia la fila de su run base y sobrescribe `variant` y las métricas.
  - `build_results.py` y `build_figures.py` la usan; también `display_name` y los campos de entrenamiento vacíos del ensemble.
- **Entrega 2** (`reports/delivery_02/`):
  - `delivery.yaml` y `figure_specs.yaml` con el modelo final `EXP-010_frcnn_anch16_nms05_tta` (DEC-009) y las 8 figuras;
  - informe (6 secciones) y slides (10 frames, unos 10 min) redactados;
  - `make bundle D=02`: 0 errores y 0 avisos, unas 6,3 páginas estimadas. Las cifras derivadas a mano se anotan en `review_notes.md`.
- **`plot_utils.plot_class_ap`:** con más de 4 modelos, la leyenda va en 4 columnas en una franja sobre las barras (subiendo el techo del eje un 22 %), en lugar de taparlas. Solo cambia la figura.
- **Redacción (2026-12-19, petición del usuario):** los textos y las figuras ya no presentan el mAP@50 como "la métrica del challenge", sino como la métrica principal de validación. Títulos: `detection metrics on validation` / `vs export confidence` (`build_figures.py`). Leyenda de las curvas de torchvision: `VOC mAP@50` (`plot_utils.load_curves`). El umbral de 0,001 se justifica como "priorizamos el mAP@50".
- **Notebook `xview_detection_d2.ipynb`:**
  - copia del de la entrega 1 (que no se toca) con `EXP_ID = 'EXP-010'`, `NMS_IOU = 0.5`, `TTA = True` y `EXPORT_CONF = 0.001`;
  - val y test se predicen con `tv_detectors.predict` y la misma inferencia del envío;
  - el zip se escribe en `submissions/notebook_d2/` para no pisar el `prediction.zip` de la entrega 1;
  - **Ejecutado:** trabajo 1428005 (debug-gpu, A100), COMPLETED en 5 min 13 s, sin errores en las celdas.
    - Val: mAP@50 53,90 %, frente a 53,91 % de `infer/EXP-010_frcnn_anch16_nms05_tta_val.json`, calculado en una V100. La diferencia de 0,02 pp se atribuye a la inferencia en float16 en otra GPU (no comprobado). mRecall 74,70 · mPrecision 3,62 · mAcc 6,04.
    - Test: 852 imágenes y 843 014 detecciones, las mismas que el envío DEC-009.

### CHG-016: fusión de detecciones (`fusion.py`), TTA de torchvision y `tools/ensemble.py` (2026-12-17)
- **`fusion.fuse`:** por imagen y clase, NMS sobre la unión de fuentes (IoU 0,5) para elegir los centros. Cada caja se asigna al centro con más IoU (> 0,5). La caja fusionada es la media de coordenadas ponderada por confianza (box voting). La confianza es Σ(score·peso) / Σ pesos (máximo 1), así que una caja que solo vio una de n fuentes queda dividida por n, como el reescalado de WBF [R12, §3]. Es una aproximación vectorizada de WBF (agrupación por NMS en lugar del recorrido secuencial).
- **TTA (IDEA-005):** `tv_detectors.predict` con `infer.augment` evalúa las 8 vistas D4 (volteo horizontal × k·90°), devuelve las cajas al marco original (`fusion.unview_boxes`) y las fusiona. Se activa con `predict.py <run> --augment`.
- **Ensemble (IDEA-004):** `tools/ensemble.py` fusiona npz guardados de varios runs (val: métricas y `preds/<tag>_val.npz`, utilizable por `compare.py`; test: `submissions/<tag>/`).
- **Comprobado en el nodo de acceso:**
  - en datos sintéticos, la inversa de las 8 vistas devuelve las cajas exactas;
  - `fuse` con dos fuentes: la caja compartida se promedia (score (0,9 + 0,7)/2 = 0,8) y la caja vista por una sola fuente pasa a 0,6/2 = 0,3;
  - en 20 imágenes reales de val, unos 0,04 s por imagen.

### CHG-015: muestreo configurable y giros de 90° en `tv_detectors.py`; runs P9 en `sweep.py` (2026-12-17)
- **`build`:** `tv_args.rpn_batch` y `tv_args.box_batch` → `rpn_batch_size_per_image` y `box_batch_size_per_image` de Faster R-CNN. Por defecto, los de torchvision (256 y 512); los runs anteriores no cambian.
- **`XviewDet(rot90=True)`:** tras los volteos, giro de k·90° (k ∈ {0..3}) con la transformación de cajas (x, y) → (y, w − x) por giro. Solo en train y solo si `tv_args.rot90`.
- **`sweep.py`:**
  - base `FRCNN2` = EXP-010 con `infer.iou` 0,5 (EXP-013);
  - runs `smoke_frcnn2` (combina los tres cambios a la vez, al 5 %, para el peor caso de memoria), `exp015`, `exp016` y `exp017`.
- **Comprobado en el nodo de acceso** (sin forward): giros correctos en datos sintéticos; el modelo de `exp015` construye los samplers 512/2048, NMS 0,5 y anclas 16–256.
- **Enviados con autorización (17/12):**
  - smoke 1425854 (`debug-gpu`, 6 CPU × 6 GB, 15 min);
  - EXP-015/016/017 = 1425855/6/7 (`standard-gpu`, 2:15, `--dependency=afterok` del smoke).

### CHG-014: estructura del informe de la entrega 2 (2026-12-14)
- **`reports/delivery_02/`** (comando `/new-delivery 2 EXP-009`): `drafts/` con los esqueletos de `reports/template/`, `delivery.yaml`, `figure_specs.yaml` y `review_notes.md`. `make results D=02` y `make sections D=02` crean `reports/overleaf/delivery_02/` y `delivery_02_{report,slides}.tex`.
- **Mismo split, métrica e inferencia que la entrega 1** (DEC-002, DEC-007), así que se mezclan en tablas y figuras: RetinaNet (EXP-007, referencia de una etapa con la misma receta) y YOLO11s (EXP-002, final de la entrega 1) junto a EXP-009..012.
- **`delivery.yaml`:** deltas `gain-stage/anch16/1024/mbv3` y `gap-yolo`; bootstraps `cmp-stage` (007→009), `cmp-anch16`, `cmp-1024`, `cmp-mbv3` (009→010/011/012) y `cmp-yolo` (final→EXP-002); barridos de EXP-013; Codabench de la entrega 1 como `cb-d1`.
- **`final`:** EXP-010_frcnn_anch16 (actualizado el 14/12 al terminar EXP-009..012; antes, EXP-009 como provisional).
- **Pendiente:** `make figures D=02`, la redacción (los borradores conservan los `\todoslot`) y `make bundle D=02`. `make results` avisa de las macros sin resultados (aún saldrían en rojo).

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

### ISS-010: el export truncaba las coordenadas a entero y costaba −0,63 pp de mAP@50 · resuelta (CHG-029)
- **Qué:** `to_submission` escribía `int(x)` (truncamiento), copiado de la celda 23 del notebook del profesor. Todas las cajas se desplazaban hasta 1 px hacia el origen. Las cajas reales son enteras (100 % de los valores), así que el truncamiento no compensa nada.
- **Medido en val** (1433412), mismo evaluador, exportando como el envío:

  | Conversión | Ensemble final | EXP-010 + TTA (envío de la entrega 2) |
  |---|---|---|
  | sin convertir | 59,04 | 53,91 |
  | **truncar (antes)** | **58,41 (−0,63)** | **53,28 (−0,63)** |
  | redondear (ahora) | 59,03 (−0,01) | 53,79 (−0,13) |
  | hacia fuera (floor/ceil) | 58,82 | 53,65 |

  - Lo que más pierde es Small car (−1,85 en el ensemble): en un objeto de unos 15 px, 1 px de desplazamiento pesa mucho en el IoU.
- **Consecuencia:** las notas de Codabench anteriores (44,78 de EXP-002 y las de la entrega 2) se obtuvieron con el truncamiento. Parte de la diferencia entre val y test viene de aquí. Las métricas de val del proyecto se calculan sin convertir, así que no están afectadas.
- **Cómo se encontró:** el nuevo `check_submission.py` (CHG-028) detectó 511 cajas con x1 = x2: astillas de menos de 1 px en el borde del tile que dejan las cajas degeneradas de la TTA de YOLO, convertidas en ancho 0 al truncar.

### ISS-009: `predict.py --split train` caía en el código de la submission · resuelta (CHG-025)
- **Qué pasó** (2026-12-21, trabajo 1431990, FAILED tras 2 min 40 s):
  - `--split train` guardó bien `preds/EXP-030_yolo11m_1024_train.npz` (6838 tiles, 20,6 ms/tile en A100);
  - después siguió por la rama de test y escribió `submissions/EXP-030/prediction.zip` con predicciones de **train**;
  - la comprobación de formato (`filename` empieza por `xview_test/`) lo paró con `AssertionError`, y la cadena de EXP-025 quedó en *DependencyNeverSatisfied*.
- **Arreglo:**
  - `predict.py` termina justo después de guardar el npz cuando el split es train;
  - se borró `submissions/EXP-030/` (no válido; nunca se subió);
  - se cancelaron 1431991/1431992 y se relanzó la cadena desde la selección: 1431993 → 1431994. El npz de train ya era válido.

### ISS-008: `load_dets` descomprimía el npz entero una vez por imagen · resuelta (CHG-016)
- **Qué pasó:** `xview_det.load_dets` leía `z['image']`, `z['boxes']`… dentro del bucle de imágenes; en un `NpzFile` cada acceso descomprime el array completo. Con 768 imágenes y unas 0,5 M detecciones tardaba minutos (en el nodo de acceso agotó un `timeout` de 120 s, 2026-12-17).
- **Efecto:** solo tiempo de CPU (también en `compare.py`, `infer_sweep.py` y `class_thresholds.py`; probablemente contribuyó a ISS-007). Los resultados no cambian.
- **Solución:** leer cada array una vez y repartir por imagen con un `argsort` estable. Comprobado: mismas detecciones y en el mismo orden que antes; la carga pasa a 0,2 s.

### ISS-007: `compare.py` SSD300 vs RetinaNet no cabe en 30 min · resuelta (2026-12-19: con 59 min, 33 min; ver DEC-011)
- **Qué pasó:** el trabajo 1399468 agotó su `--time` de 30 min sin escribir resultado.
- **Por qué:** cada uno de esos runs exporta unas 1,15 M detecciones (SSD llega al tope de 1500 en todas las imágenes), más del doble que YOLO (unas 0,5 M). El bootstrap (500 réplicas) recalcula la curva PR sobre todas ellas; con YOLO ya tardó 14,5 min.
- **Opciones:** repetir con `--time 0:59` (máximo de `debug`), con `--n-boot 200` o con `--conf 0.01` (recorta la cola de baja confianza, con efecto mínimo en el AP, según EXP-008). La diferencia (+15,9 pp) es tan grande que el IC no cambiará la conclusión.
- **Mitigación (2026-12-14):** los bootstraps de la entrega 2 se lanzaron con `--conf 0.01` y `--time 0:59`. EXP-007 (RetinaNet) frente a EXP-009 tardó 20 min 49 s; los demás, 10–14 min (CMP 1422026..30). El de SSD frente a RetinaNet sigue sin lanzarse (no hace falta para la entrega 2).

---

## Ideas pendientes (backlog)

### IDEA-001: umbral de confianza de exportación · prioridad alta
- **Qué:** barrer `conf` (0,001…0,5) sobre las detecciones de val guardadas, sin reentrenar, y elegir el del envío (EXP-008).
- **Por qué:** el mAP@50 premia exportar muchas detecciones de baja confianza, porque solo añaden cola a la curva PR [R6]. Mean Precision y Mean Accuracy, en cambio, cuentan todas las exportadas como FP o TP, así que bajan.
- **Coste:** segundos (filtrado de `Records`).
- **Éxito:** un `conf` que mantenga el mAP@50 a < 0,2 pp del máximo y mejore las otras tres.

### IDEA-007: RT-DETR-L a 1024 con giros, para la diversidad del ensemble · prioridad media (2026-12-21)
- **Estado:** probada → EXP-035: peor solo (52,66); en el ensemble, 59,20 (EXP-029e), +0,15 no concluyente a conf 0,001. Candidato para EXP-028.
- **Qué:** detector con transformer, sin anclas ni NMS (Ultralytics `rtdetr-l.pt`).
- **Por qué:** el ensemble gana sobre todo con modelos que se equivocan distinto (EXP-022, EXP-029). Un detector con predicción por conjuntos aporta errores menos correlacionados con YOLO y Faster R-CNN [R16].
- **Coste y riesgo:** parecido a EXP-033, más la descarga de pesos y un smoke test. Los DETR suelen ser más débiles en objetos pequeños y aquí hay tiles con más de 1000 objetos (límite de consultas: 300 por defecto).
- **Éxito:** IC > 0 del ensemble de 4 + RT-DETR frente al de 4, aunque solo no gane a YOLO.

### IDEA-008: negativos difíciles para Truck y Building (EXP-025 del plan) · prioridad media (2026-12-21)
- **Estado:** probada → EXP-025: sin mejora (−0,23, n.s.). Variante pendiente: puntuar solo Truck (baja prioridad).
- **Qué:** sobremuestrear en el entrenamiento los tiles con más falsos positivos de fondo del modelo base (EXP-032), calculados en train con validación cruzada o con predicciones de train.
- **Por qué:** EXP-018 mide que quitar los FP de fondo subiría Truck +23,7 pp, el error dominante de la clase más débil. Es heurística de *hard example mining*, sin cita verificada todavía.
- **Coste:** 2,6 h de GPU más el código del muestreador (Ultralytics no tiene pesos por imagen; habría que duplicar entradas en la lista de train).
- **Éxito:** AP de Truck +2 pp, con un IC del mAP que no baje de −0,3.

### IDEA-006: mejorar las cuatro métricas a la vez (entrega 3) · prioridad alta
- **Qué:** el análisis completo de EXP-018 (tipos de FP, supresión entre clases, umbral global y por clase con CV por escenas de EXP-014) y técnicas que mejoren la ordenación: más épocas con giros (EXP-017 seguía subiendo), ensemble (IDEA-004).
- **Por qué:** el envío de la entrega 2 (DEC-009) da mAP 48,36 pero Accuracy 6,44 y Precision 3,63. Petición del usuario: en la entrega 3, intentar mejorar todas las métricas.
- **Éxito:** subir mAcc y mPrec en val sin perder más de ~1 pp de mAP@50 (IC del bootstrap).

### IDEA-005: TTA (volteos y giros en inferencia) con fusión de cajas sobre el modelo final · prioridad alta
- **Qué:** predecir sobre la imagen original y sus transformaciones (volteos y giros), deshacer la transformación en las cajas y fusionarlas (WBF [R12] o NMS 0,5).
- **Por qué:** promedia predicciones inestables y mejora la ordenación por confianza (mismo diagnóstico que EXP-015). Sin reentrenar.
- **Coste:** minutos de `debug-gpu`; hay que escribir la TTA para torchvision (`predict.py --augment` solo existe para YOLO).
- **Éxito:** IC de Δ mAP@50 > 0 frente al modelo sin TTA.
- **Probada (2026-12-17), 1425862 COMPLETED en 3 min 55 s (`debug-gpu`, r2n6, exit 0):** TTA de 8 vistas D4 sobre EXP-010 con NMS 0,5 (`experiments/infer/EXP-010_frcnn_anch16_nms05_tta_val.json`):
  - mAP@50 **53,91 %** (+2,92 pp sobre 50,99, sin TTA) · mRecall 74,73 · mPrecision 3,62 · mAcc 6,04. 728 751 detecciones (+39 %).
  - AP: Small car 78,96 (+1,93) · Bus 52,82 (+4,58) · Truck 17,57 (+1,25) · Building 66,31 (+3,94).
  - **IC** (CMP 1425866, COMPLETED, conf 0.01): Δ mAP@50 **+3,01 pp, IC 95 % [+2,26, +3,66]**, P(Δ ≤ 0) = 0,000: **mejora**. A conf 0.01, mRec +3,22; mAcc −2,90 y mPrec −1,94, por las detecciones extra de baja confianza.
  - **TTA de YOLO11s** (1425868, COMPLETED en 31 s; Ultralytics `augment` = volteo + escalas 1 / 0,83 / 0,67, NMS 0,5): mAP@50 50,39 (+0,48 sobre 49,91, sin TTA) · mRec 62,82 · mPrec 7,66 · mAcc 9,65; 436 963 detecciones. Le aporta mucho menos que a Faster R-CNN; su TTA no incluye giros. A conf 0.001 baja algo mAcc y mPrec, porque aparecen más detecciones de baja confianza (las vistas por pocas vistas quedan divididas por 8); se recuperan con el umbral de exportación.

### IDEA-004: ensemble YOLO11s + Faster R-CNN (EXP-010) con Weighted Boxes Fusion · prioridad media
- **Qué:** fusionar las detecciones de val (y de test) de EXP-002 y EXP-010 con WBF, sin reentrenar.
- **Por qué:** empatan en mAP@50 (CMP 1422030) pero con errores distintos (EXP-010 tiene más recall y YOLO11s más precisión). WBF promedia las cajas solapadas de modelos distintos en lugar de descartarlas [R12].
- **Coste:** CPU, unos minutos con las predicciones de val guardadas; hay que escribir la fusión.
- **Éxito:** IC del bootstrap frente a EXP-002 > 0 en mAP@50.
- **Nota (2026-12-16):** repriorizada a alta en la propuesta de `next-ideas`. Mezcla una y dos etapas, así que sería un modelo combinado, no "el mejor de dos etapas". Las predicciones de val con NMS 0,5 de los dos modelos ya existen (`preds/*_nms05_val.npz`).
- **Probada (2026-12-17), 1425863 COMPLETED en 31 s (`debug`, r3n1, exit 0):** ensemble 1:1 de `EXP-002_yolo11s_nms05` y `EXP-010_frcnn_anch16_nms05` (`experiments/infer/ens_yolo_frcnn_val.json`):
  - mAP@50 **54,96 %** (+3,97 pp sobre Faster R-CNN con NMS 0,5; +5,05 sobre YOLO11s con NMS 0,5) · mRecall 73,48 · mPrecision 5,11 · mAcc 8,25. 527 024 detecciones, el mismo volumen que cada modelo por separado.
  - AP: Small car 80,55 · Bus 54,42 · Truck 18,00 · Building 66,87; todas las clases por encima de los dos modelos.
  - Coherente con [R12]: los dos modelos empatan pero se equivocan distinto (CMP 1422030), así que promediar cajas mejora la ordenación. **IC** (CMP 1425867, COMPLETED, conf 0.01): Δ mAP@50 **+3,90 pp, IC 95 % [+3,19, +4,82]** frente a `EXP-010_frcnn_anch16_nms05`, P(Δ ≤ 0) = 0,000: **mejora**. A diferencia de la TTA, también suben mAcc (+1,01) y mPrec (+1,16) a conf 0.01.
- **Ensemble con TTA en los dos modelos** (`EXP-002_yolo11s_nms05_tta` + `EXP-010_frcnn_anch16_nms05_tta`, 1:1, tag `ens_yolo_frcnn_tta`; 1425869, COMPLETED en 44 s, enviado con autorización):
  - mAP@50 **56,11 %** (+1,15 pp sobre el ensemble sin TTA; +5,12 sobre Faster R-CNN con NMS 0,5) · mRec 74,10 · mPrec 4,24 · mAcc 6,97. 630 095 detecciones.
  - AP: Small car 80,85 · Bus 55,84 · Truck 19,14 · Building 68,60.
  - **IC frente al ensemble sin TTA** (CMP 1425881, COMPLETED, conf 0.01): Δ mAP@50 **+1,23 pp, IC 95 % [+0,67, +1,66]**, P(Δ ≤ 0) = 0,000: **mejora**. A conf 0.01: mRec +1,60, mAcc −2,33, mPrec −1,93.
  - **Submission** (enviado con autorización, 2026-12-17):
    - predicciones de test con TTA: YOLO11s 1425882 y FRCNN 1425883 (`debug-gpu`, 15 min, `predict.py --iou 0.5 --augment --tag nms05_tta`);
    - fusión 1:1 en `submissions/ens_yolo_frcnn_tta/`: 1425884 (`debug`, `afterok` de los dos anteriores);
    - conf 0.001 (DEC-008).
  - **Submission validada** (1425882/3/4, todos COMPLETED):
    - test con TTA: YOLO11s 507 940 detecciones (31 s), FRCNN 843 014 (2 min 50 s); `predict.py` además escribió `submissions/EXP-002_nms05_tta/` y `submissions/EXP-010_nms05_tta/`;
    - `submissions/ens_yolo_frcnn_tta/prediction.zip`: 17 MB, 852 imágenes, todas con detecciones; **730 730 detecciones**, como mucho 1500 por imagen; conf en [0,001, 1,0]; esquema de la celda 23 (claves, `filename` = `xview_test/…`, confianza como cadena);
    - por clase: Building 446 766 · Small car 198 488 · Truck 62 685 · Bus 22 791;
    - nota de Codabench: *pendiente* (la sube el usuario).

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

### DEC-007: alcance y calendario de la entrega 2 (2026-12-14)
- **Enunciado:** "Evaluate two-stage object detectors, such as Faster R-CNN", con comparación frente a la entrega 1. **Cierre el 2026-12-20** (dato del usuario).
- **Alcance (decisión del usuario):** solo Faster R-CNN de torchvision (v2 R50-FPN y MobileNetV3-FPN). R-FCN y Cascade R-CNN exigirían mmdetection o detectron2, con riesgo de incompatibilidad con torch 2.6 y Python 3.13.
- **Diseño:**
  - EXP-009 replica EXP-007 (RetinaNet R50-FPN v2: entrada 800, 18 épocas, SGD, misma inferencia) cambiando solo el paradigma, de una a dos etapas [R3, R9].
  - EXP-010 (anclas), EXP-011 (resolución) y EXP-012 (backbone) cambian un factor cada uno respecto a EXP-009 y se envían a la vez.
  - EXP-013 ajusta la inferencia del mejor.
  - El modelo final de dos etapas se compara con YOLO11s (EXP-002) mediante bootstrap.
- **Prioridad si la cola se atasca:** EXP-009 > EXP-010 > EXP-011 > EXP-012.
- **Por qué anclas de 16 px:** la RPN marca como positivo un ancla con IoU ≥ 0,7 [R9, §3.1.2]. Un coche de 15 × 15 px frente a un ancla de 32 × 32 tiene IoU = 225/1024 ≈ 0,22, así que solo obtiene la asignación de "ancla de máxima IoU" de cada GT. Con 16 px el IoU sube a ≈ 0,88.

---

### DEC-008: envío de la entrega 2 = EXP-010 + NMS 0,5, conf 0.001 y umbral global (2026-12-15)
- **Decisión del usuario:** el leaderboard ordena **solo por mAP@50**, así que se envía el modelo final de dos etapas con NMS 0,5.
- **Umbral:** conf **0.001** y global, el que maximiza el mAP@50 en val (EXP-013: 50,99 frente a 50,73 con 0.01). El umbral por clase (EXP-014) no se usa: mejora mAcc y mPrec a costa de mAP.
  - Sustituye, para este envío, el criterio de DEC-006 (0.01, pensado para equilibrar las cuatro métricas).
- **Matiz:** igual que en DEC-006, la regla del ranking la aporta el usuario y los valores salen de val. La nota de test no se usa para decidir.
- **Aplicado en:** `predict.py EXP-010_frcnn_anch16 --iou 0.5 --conf 0.001 --max-det 1500 --tag nms05` → `submissions/EXP-010_nms05/` (trabajo 1423205, `debug-gpu`).
- **Submission validada** (1423205, COMPLETED en 43 s, A100 r2n4, exit 0):
  - 852 imágenes, todas con detecciones; **601 181 detecciones**, como mucho 1500 por imagen.
  - Conf entre 0,001 y 0,997; esquema de la celda 23 comprobado por `predict.py`.
  - Por clase: Building 335 493 · Small car 160 121 · Truck 73 804 · Bus 31 763.
  - `prediction.zip`: 14 MB, del mismo orden que el primer envío de la entrega 1 (EXP-002, conf 0.001: 589 678 detecciones, 14 MB), que Codabench aceptó.
  - Nota de Codabench: *pendiente* (la sube el usuario).

### DEC-009: el envío de la entrega 2 es `EXP-010_nms05_tta` (2026-12-18)
- **Decisión del usuario:** garantizar para la entrega 2 un solo envío a Codabench, `submissions/EXP-010_nms05_tta/` (Faster R-CNN R50-FPN v2, anclas 16–256, NMS 0,5 y TTA de 8 vistas D4, conf 0.001). No sube muchos modelos.
- **Motivo:** la entrega pide detectores de dos etapas. Es el mejor de dos etapas en val (mAP@50 53,91; TTA frente a sin TTA: IC [+2,26, +3,66]). El ensemble con YOLO11s (56,11) mezcla una y dos etapas: en el informe va como resultado aparte, sin envío garantizado.
- **Archivo:** 852 imágenes, 843 014 detecciones, 19 MB (el mayor hasta ahora). Si Codabench lo rechaza, se regenera con conf 0.005.
- Sustituye a DEC-008 en cuanto a qué se envía (DEC-008 era EXP-010 + NMS 0,5 sin TTA); el criterio de umbral (decide el mAP@50) se mantiene.
- **Nota de Codabench (aportada por el usuario el 2026-12-18; test, no se usa para decidir):** mAP@50 **48,36** · Accuracy 6,44 · Precision 3,63 · Recall 74,36.
  - Frente a val (53,91): −5,55 pp, una caída del orden de la de la entrega 1 (EXP-002: 49,52 en val → 44,78 en test, −4,74).
  - Frente al primer envío de la entrega 1 (EXP-002, conf 0.001): +3,58 pp de mAP@50 en test.
  - Accuracy y Precision bajas, como se esperaba con conf 0.001 y 843 k detecciones (DEC-008).

### DEC-010: el informe de la entrega 2 cubre las dos fases (2026-12-18)
**Contexto:** el enunciado pide un solo informe de ambas fases, aunque en Codabench sean dos entregas distintas (lo indica el usuario).
**Decisión:**
- `reports/delivery_02/` pasa a ser el informe y las slides conjuntos de una etapa (EXP-001..008) y dos etapas (EXP-009..017). Título: "Detectores de una y dos etapas…".
- Se mantienen los límites del bundle (unas 6 páginas y 10 frames), así que la fase 1 se resume en una decisión (familia y talla) y el umbral se trata en común.
- Cada fase conserva su notebook (`xview_detection.ipynb` y `xview_detection_d2.ipynb`).
**Cambios:**
- `delivery.yaml` añade SSD (EXP-006), YOLO11n (EXP-001), `cmp-size` y los deltas de la fase 1.
- Las figuras `metric_bars` y `class_ap` muestran los 8 modelos; `losses`, SSD, YOLO11s, RetinaNet y Faster R-CNN.
- Referencias renumeradas: [2] SSD, [8] Faster R-CNN, [9] Fast R-CNN, [10] WBF.
- `make bundle D=02`: 0 errores, ~1717 palabras (~6,0 páginas estimadas), 10 frames y 10,5 min de notas.

### DEC-013: modelo final de la entrega 3 = ensemble de 4 sin YOLO11m a 640 (2026-12-22)
- **Elegido:** EXP-017b + EXP-005 + EXP-030 + EXP-033 con TTA, fusión 1:1, IoU 0,5, conf 0,001 (59,03 en val).
- **Por qué** (EXP-028, regla del plan §5.3: "si la diferencia es incierta, conservar la más sencilla"):
  - Las alternativas más complejas no se distinguen del ensemble de 5 con IC por escena: + RT-DETR +0,15 [−0,06; +0,44]; + rescoring E4 +0,24 [−0,28; +1,16].
  - Quitar EXP-003 (YOLO11m a 640) del ensemble de 5 cambia −0,02 [−0,24; +0,19]. Es el miembro con menor aportación, así que un modelo menos por el mismo mAP.
- **Coste:** Truck −0,12 y Bus −0,13 frente al de 5, dentro del ruido.
- **Advertencia:** la ablación se elige sobre val, el mismo conjunto que la mide. El efecto de esa selección es pequeño porque solo se quita el miembro con aportación ≈ 0, pero conviene tenerlo presente.
- **Descartados:** EXP-029e y E4 (no concluyentes). Siguen siendo opciones si se quiere apostar por la estimación puntual, pero no se justifican con la evidencia.

### DEC-014: entrega final del trabajo (2026-12-29)
**Contexto:** el enunciado del trabajo (PDF "Computer Vision Assignment 2026-2027", aportado por el usuario) pide, antes del **martes 12/01/2027 a las 23:55**:
- **un solo informe PDF** que cubra todas las fases de **las dos competiciones**, con todos los experimentos (no solo el mejor), curvas de pérdida y métricas, matrices de confusión, curvas PR y la opinión sobre el uso de CeSViMa;
- **un notebook por fase** con la implementación y los resultados del mejor modelo de esa fase;
- al menos un envío a Codabench por fase;
- presentaciones de 10 minutos, opcionales.

**Decisiones del usuario:**
- **Informe** de reconocimiento (5 fases, `../image-recognition`) y detección (3 fases) en un PDF, en español, de 20-25 páginas + apéndice. Los informes intermedios (cuyas versiones del repo son las finales) son **la base, no la directriz**: el texto se redacta de nuevo con un hilo propio y se reutilizan sus datos (macros, tablas, figuras).
- **Notebook de la fase 3 de detección:** hace inferencia con los pesos entrenados; el código de entrenamiento queda incluido tras un flag.
- **Modelo congelado** (DEC-013). Solo un barrido barato en CPU, EXP-036 (umbral + consenso entre miembros), para la discusión precisión frente a mAP.
- **Slides de la fase 3:** al final, si da tiempo.

**Consecuencias:**
- La entrega 3 (DEC-011) termina aquí. EXP-026/027 pasan a trabajo futuro.
- Se trabaja en solo lectura sobre el material de `../image-recognition`, salvo para cerrar sus pendientes (EXP-084, notebooks de las fases 4-5 e informe de la fase 5), que se registran en su propia bitácora.

### DEC-011: alcance y protocolo de la entrega 3 (2026-12-19)
**Enunciado:** "Conduct all previously planned experiments and tests that could not be completed in earlier phases, refining the final model". Abre el 22/12/2026 y cierra el **5/7/2027**. El usuario aporta un plan detallado (§1–§5): inventario de pendientes, protocolo, diagnóstico EXP-018, refinamiento EXP-019..027 y selección EXP-028.
**Decisiones:**
- **Inventario:** `experiments/experimentos.csv`, una fila por prueba con las columnas del plan (`id, fase, fuente_original, hipotesis, control, variante, estado, configuracion, particion, semilla, resultados, decision`). Es distinto de `experiments/experiments.csv`, el registro de runs que escribe `train_det.py`.
- **Identificadores:** se conservan los originales (EXP-003/004/005, EXP-008, EXP-014, EXP-017, EXP-018, ISS-007, IDEA-003/004). Las comprobaciones de protocolo van como CHK-0N y las propuestas nuevas, como EXP-019..028.
- **Prioridad:** primero las pruebas recuperadas; si faltan recursos, se recortan las extensiones nuevas.
- **Protocolo:** el mismo split por escena (DEC-002, ya agrupado por escena), las mismas métricas y el mismo evaluador. El mAP@50 de val decide; se añaden AP, precisión y recall por clase, cajas por tile y ms/tile. Codabench solo comprueba la configuración elegida.
- **Discrepancias detectadas en el plan:**
  - Variante A de EXP-019 ("suma de confianzas / 8"): `fusion.fuse` suma **todas** las cajas del grupo, aunque una vista aporte varias, y recorta a 1. "Una contribución por vista" es un cambio respecto al histórico, así que A se mide en sus dos versiones.
  - EXP-021 necesita LightGBM, que no está en `requirements.txt`.

**Primer lote (2026-12-19), autorizado por el usuario. Todos COMPLETED, exit 0:**
- **CHK-01** (1428038, `debug-gpu`, A100, 25 s): YOLO11s repredicho en val con sus pesos da mAP@50 **49,53** (histórico 49,52) y 498 812 detecciones (histórico 498 850). Reproducido; la diferencia es compatible con fp16. 21,7 ms/tile.
- **Predicciones por vista del modelo final** (1428037, `debug-gpu`, A100, 2 min 33 s; CHG-018): val mAP@50 **53,90**, 728 712 detecciones, 181 ms/tile con TTA.
  - `preds/EXP-010_frcnn_anch16_nms05_tta_e3_views_val.npz`: 4 297 057 detecciones en las 8 vistas, de 521 k a 553 k por vista.
  - La vista 0 (identidad) da exactamente las 522 438 detecciones del modelo sin TTA: comprobación de coherencia.
- **IC que faltaban** (`tools/compare.py`, conf 0,01, 500 réplicas; frente a `EXP-010_frcnn_anch16_nms05`):
  - EXP-015 (muestreo): +0,51 pp, IC [−0,43; +1,40] → no concluyente;
  - EXP-016 (anclas 16 + 1024): −0,45 pp, IC [−1,34; +0,72] → no concluyente;
  - EXP-017 (giros): +0,57 pp, IC [−0,20; +1,35], P(Δ ≤ 0) = 0,06 → no concluyente, pero es el más cercano a mejorar (→ EXP-017b, más épocas).
- **ISS-007** (`debug`, 59 min de límite):
  - SSD → RetinaNet: +15,95 pp, IC [+13,72; +18,30] (33 min);
  - RetinaNet → YOLO11n: +13,46 pp, IC [+9,96; +16,54] (21 min).
  - El orden de la fase 1 es significativo.

## Referencias externas

- [R1] Lam, D. et al. (2018). *xView: Objects in Context in Overhead Imagery*. arXiv:1802.07856.
- [R2] Liu, W. et al. (2016). *SSD: Single Shot MultiBox Detector*. ECCV.
- [R3] Lin, T.-Y., Goyal, P., Girshick, R., He, K., Dollár, P. (2017). *Focal Loss for Dense Object Detection* (RetinaNet). ICCV.
- [R4] Redmon, J., Divvala, S., Girshick, R., Farhadi, A. (2016). *You Only Look Once: Unified, Real-Time Object Detection*. CVPR.
- [R5] Jocher, G., Qiu, J. (2024). *Ultralytics YOLO11* (software). https://github.com/ultralytics/ultralytics
- [R6] Everingham, M. et al. (2010). *The PASCAL Visual Object Classes (VOC) Challenge*. IJCV 88.
- [R7] Lin, T.-Y. et al. (2017). *Feature Pyramid Networks for Object Detection*. CVPR.
- [R8] Lin, T.-Y. et al. (2014). *Microsoft COCO: Common Objects in Context*. ECCV.
- [R9] Ren, S., He, K., Girshick, R., Sun, J. (2015). *Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks*. NeurIPS.
- [R10] Li, Y., Xie, S., Chen, X., Dollár, P., He, K., Girshick, R. (2021). *Benchmarking Detection Transfer Learning with Vision Transformers* (receta de Faster R-CNN v2 de torchvision). arXiv:2111.11429.
- [R11] Lipton, Z. C., Elkan, C., Narayanaswamy, B. (2014). *Optimal Thresholding of Classifiers to Maximize F1 Measure*. ECML PKDD.
- [R13] Girshick, R. (2015). *Fast R-CNN*. ICCV.
- [R12] Solovyev, R., Wang, W., Gabruseva, T. (2021). *Weighted boxes fusion: Ensembling boxes from different object detection models*. Image and Vision Computing, 107.
- [R14] Bolya, D., Foley, S., Hays, J., Hoffman, J. (2020). *TIDE: A General Toolbox for Identifying Object Detection Errors*. ECCV. Tipos de error (clasificación, localización, ambos, duplicado, fondo, omitido) con umbrales t_f y t_b.
- [R15] Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., Liu, T.-Y. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS. Gradient boosting con histogramas; se usa como clasificador TP/FP en el rescoring (EXP-021).
- [R16] Zhao, Y., Lv, W., Xu, S., Wei, J., Wang, G., Dang, Q., Liu, Y., Chen, J. (2024). *DETRs Beat YOLOs on Real-time Object Detection* (RT-DETR). CVPR.
- [R17] Shrivastava, A., Gupta, A., Girshick, R. (2016). *Training Region-based Object Detectors with Online Hard Example Mining* (OHEM). CVPR.
- [R18] Wolpert, D. H. (1992). *Stacked generalization*. Neural Networks, 5(2), 241–259.
- [R19] Davison, A. C., Hinkley, D. V. (1997). *Bootstrap Methods and their Application*. Cambridge University Press. Cap. 3.8 (datos con estructura jerárquica: remuestrear los conglomerados).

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
