# Notas de revisión: entrega 2

- **Estado (2026-12-18):** informe y slides redactados; `make bundle D=02` con 0 errores y 0 avisos (~6,3 páginas estimadas).
- `final` = EXP-010 + NMS 0,5 + TTA (`EXP-010_frcnn_anch16_nms05_tta`, DEC-009). Las variantes de inferencia se leen de `experiments/infer/*_val.json` (CHG-017).
- `cb-final` = nota de Codabench del envío DEC-009 (mAP 48,36), facilitada por el usuario y anotada en DEC-009.

## Cifras escritas a mano (no salen de `\res{}`); revisar
- IoU de cuadrados concéntricos = (s/a)²: un objeto de 16 px frente a un ancla de 32 da 0,25. Es un cálculo, no una medida.
- "un 40 % más lento" (1024 frente a 800) y "55 %": cocientes de `time_train_s`/s por época de EXP-011 y EXP-016 frente a sus bases, según LOGBOOK.
- "48 % de objetos en tiles con más de 128": del diagnóstico de EXP-015 en LOGBOOK, no de `experiments/`.
- "la pérdida de val se estabiliza hacia la época 7" y "el mAP se aplana desde la época 10": lectura de la figura `losses`/`map_curves`.
- "NMS 0,5 elimina casi la mitad de las detecciones": de EXP-013 en LOGBOOK (número de detecciones con NMS 0,5 y 0,7).
- "Truck no pasa de una precisión de 0,4" (nota de las slides): lectura de la curva PR.
- Umbrales del barrido (0,001 / 0,4) y NMS (0,4–0,7): son valores de configuración, no resultados.
