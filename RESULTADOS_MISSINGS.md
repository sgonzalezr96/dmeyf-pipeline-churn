# Resultados de faltantes

La [metodología](experimentos/missings/README.md) define el control, los indicadores de ausencia y Ridge iterativo. La selección usa 2019. El pipeline completo de 2020 mide la operación con los tres modelos y un límite de 15 minutos por mes.

## Recuperación desde `cbf747f`

- **Bootstrap base:** se reinició en este entorno con el dataset público del curso y las dependencias de `uv.lock`. Ya completó la ingesta de 201901–201912, los chequeos y el cálculo de variables. Alcanzó la etapa 4 de 6 y empezó a entrenar la estrategia A. El tiempo y el pico RSS finales siguen pendientes.
- **Simulación y comparación:** todavía no hay resultados nuevos de 2020 ni del walk-forward de 2019.

## Checkpoint anterior

- **Bootstrap base:** terminó la ingesta de 201901–201912, los chequeos de calidad y el cálculo de variables. La sesión `churn-missings-base` está en la etapa 4 de 6, entrenando la estrategia A. El bootstrap todavía no registró un tiempo final ni un pico de memoria final.
- **Simulación 202001–202006:** en cola detrás del bootstrap. Todavía no hay meses con medición completa.
- **Comparación de faltantes:** la sesión `churn-missings-comparacion` espera a que termine la base. Todavía no hay evaluaciones mensuales de 2019 ni resultados operativos de las variantes.
- **Pruebas de código:** `pytest -q -rs tests/test_variables.py tests/test_lab.py` dio 11 aprobadas y 2 omitidas. Ambas se omitieron porque el fixture requiere un pipeline base en `~/prueba_base` y esa ruta no existe.

## Logs locales

- Base y simulación mensual: `~/missings-runs/base.sqI7dau6/` (`bootstrap.log`, `ejecucion.log`, `mediciones.csv` y logs mensuales).
- Comparación y operación de variantes: `~/missings-runs/comparacion.r4X4rDDa/` (`ejecucion.log`, `walk_forward.log` cuando arranque, y subdirectorios `indicadores/` y `ridge/`).
