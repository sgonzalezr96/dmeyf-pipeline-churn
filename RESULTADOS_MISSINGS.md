# Experimento de faltantes

La evaluación está en curso. Se implementaron el control, los indicadores de ausencia con NaN y los indicadores con Ridge iterativo sobre cinco atributos. La [metodología y el código](experimentos/missings/README.md) especifican los cortes, el grupo fijo, las semillas y la separación entre la selección con 2019 y la simulación operativa de 2020.

El bootstrap base inició con todos los clientes. La cola guarda tiempo de pared, pico de memoria y código de salida de cada etapa. Todavía no hay ganancias, comparaciones de estabilidad ni tiempos completos para publicar. El límite de 15 minutos se evaluará por mes con los tres modelos y el pipeline completo.
