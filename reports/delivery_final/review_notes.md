# Notas de revisión: informe final (DEC-014)

## Datos añadidos después de la redacción

- **Notas de Codabench de las fases 1 y 2 de reconocimiento** (dadas por el usuario el 2026-12-29): 53,23 % y 55,26 % de *accuracy*.
  - Van como `constants` (`rec-test-d1`, `rec-test-d2`) en `delivery.yaml`, en el Cuadro 1 y en la fase 2 de la Sección 3.
  - Quedan unos 8-9 pp por debajo de la validación (0,616 y 0,643 de media de 3 semillas; 0,609 y 0,642 en el run del notebook), cuando desde la fase 3 la diferencia es de 1 pp o menos. El informe lo dice sin dar la cifra del salto y sin explicar la causa: sin etiquetas de test no se puede diagnosticar.
  - Una hipótesis no comprobada, que no va en el informe: la partición de validación es aleatoria y estratificada, no por escena, y podría favorecer más a una red densa sobre píxeles que a una CNN.

## Afirmaciones que conviene revisar

- **«Hasta el 23/10/2026 (EXP-001..039 de reconocimiento) se entrenó en un portátil con una RTX 4050»** (Sección 5 y README). Sale de CHG-006 y CHG-029 de la bitácora de reconocimiento y de que `sacct` no tiene trabajos de reconocimiento antes de esa fecha.
- **Tabla de CeSViMa.** Cubre los trabajos hasta el 28/12/2026 (`scripts/cesvima_usage.py --until 2026-12-29T00:00`). Quedan fuera los de EXP-036 y los de los notebooks finales.
  - Para actualizarla antes de entregar: `python scripts/cesvima_usage.py` (es ligero; se puede ejecutar en `debug`) y después `make results D=final`.
- **«Sin permiso para `sinfo`»** y **«`/tmp` del nodo de acceso casi lleno»**: observados el 23/10/2026 (`~/.claude/CLAUDE.md`). Si el CAU los ha cambiado, habría que quitarlos.
- **EXP-018** (cuánto AP se pierde por cada tipo de error). Va como `constants`, porque la fuente es un CSV (`experiments/exp018/EXP-010_frcnn_anch16_nms05_tta_e3_impact.csv`), no un JSON.
- **Error estándar de la validación de reconocimiento** (`rec-val-se` = 0,8 pp). Está calculado a mano con la fórmula binomial, con p = 0,857 y n = 1875.

## Decisiones de redacción

- **Texto nuevo.** Los informes intermedios dan los datos (macros, tablas y figuras con prefijo), pero no se copia ninguna sección literal (indicación del usuario).
- **Sin IDs de la bitácora** (indicación del usuario, 2026-12-29). Ni el texto ni las tablas citan EXP/DEC/ISS; `check_bundle.py` lo comprueba (`hide_logbook_ids`). Las figuras, con sus pies, se reutilizan de las entregas y pueden llevar IDs en las etiquetas o en el pie: es intencionado.
- **mAP@50.** No se presenta como «la métrica del challenge»: se dice que es la única de las cuatro que no depende del umbral de exportación.
- **Fase 5 de reconocimiento.**
  - Se presenta con la *accuracy* fuera de fold (validación cruzada).
  - En el Cuadro 1 se advierte que esa cifra no es comparable de forma estricta con la validación 90/10 de las fases anteriores.
- **El 86,89 % de `EXP-081_solo`** no se menciona. El envío fijado de antemano es `EXP-081_mix` (86,64 %), y el otro se vio después (DEC-020 de reconocimiento).
- **Slides de la fase 3 de detección:** pendientes y opcionales (plan, paso 4).

## Antes de subir a Overleaf

1. Compilar `delivery_final_report.tex` con pdfLaTeX: no hay LaTeX local, así que la compilación no está comprobada. Hay que revisar:
   - las figuras en pareja con `minipage`;
   - las tablas del apéndice con `\resizebox`;
   - que la extensión real quede en 20-25 páginas más el apéndice (la estimación es de unas 20,7).
2. Buscar en el PDF «??»: no debería quedar ninguna clave sin definir (`make check` no encontró ninguna).
