# Evaluación de faltantes

- **A, control** usa la anulación de variables rotas y el tratamiento nativo de NaN de LightGBM.
- **B, indicadores** agrega una columna de ausencia por variable después de calcular lags y deltas. Los NaN originales se conservan.
- **C, Ridge** conserva los indicadores previos a la imputación. Imputa únicamente los valores faltantes de cinco atributos originales relacionados con las roturas documentadas de 201905 y 201910: `mrentabilidad`, `mrentabilidad_annual`, `mcomisiones`, `mactivos_margen` y `mpasivos_margen`. Usa cinco pasadas, mediana inicial y Ridge con penalización 1, intercepto y predictores estandarizados. Si un atributo no tiene observaciones de entrenamiento continúa faltante. Los lags, deltas y demás atributos conservan sus NaN.

## Selección con 2019

Se sigue EXPERIMENTOS.md. Para puntuar de 201906 a 201910 se entrena de 201903 a t−2, con todas las bajas y un sorteo idéntico del 5 % de CONTINUA por mes y semilla. Ridge se ajusta sobre las filas de entrenamiento de cada semilla. Se puntúa el mes completo con las cinco semillas del protocolo. Se comparan crudo (modelo A del pipeline) y rank (familia que comparten C y B). La congelación de A/C y el reentreno de B se reproducen en la simulación operativa, con sus semillas, muestreo e hiperparámetros productivos.

La comparación primaria es la diferencia de ganancia al corte fijo del ensamble contra su control. Para cada familia se exige una mejora en al menos cuatro de los cinco meses y que la diferencia media supere el desvío de los deltas pareados por mes y semilla, centrados dentro de cada mes. Se registran también AUC y ganancia óptima.

## Medición operativa

Cada variante lleva su propio bootstrap y seis corridas mensuales completas de 202001 a 202006, con los tres modelos y todos los pasos. El tiempo de cada mes se mide de punta a punta desde el lanzamiento de la simulación mensual con el CSV ya exportado, y se contrasta con 900 segundos. El pico RSS se mide sobre el proceso de cada etapa. En las estrategias operativas, el transformador se ajusta sobre las filas etiquetadas de la ventana del modelo antes del submuestreo por semilla, igual que la preparación del Dataset de LightGBM. Los meses de 2020 se usan para verificar operación. La ganancia de los meses sin clase por el rezago de dos meses queda vacía.

Los logs, datos, modelos y predicciones individuales permanecen fuera del repositorio. El CSV walk-forward guarda resultados agregados por semilla y ensamble y una huella del sorteo, sin IDs de clientes. CSV, resumen y dashboard se regeneran desde los resultados guardados.
