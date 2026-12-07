"""Indicadores y Ridge iterativo ajustado exclusivamente sobre el entrenamiento."""

import numpy as np


# Atributos originales afectados por las roturas documentadas de 201905 y 201910.
GRUPO_RIDGE = ("mrentabilidad", "mrentabilidad_annual", "mcomisiones",
               "mactivos_margen", "mpasivos_margen")
VARIANTES = ("control", "indicadores", "ridge")


def _estado_ridge(X, features):
    indices = [features.index(nombre) for nombre in GRUPO_RIDGE if nombre in features]
    indices = [j for j in indices if np.isfinite(X[:, j]).any()]
    valores = X[:, indices].astype(np.float64)
    faltan = ~np.isfinite(valores)
    medianas = np.nanmedian(np.where(faltan, np.nan, valores), axis=0)
    valores = np.where(faltan, medianas, valores)
    pasos = []
    if len(indices) >= 2:
        # Ridge con intercepto, penalización 1 y predictores estandarizados sobre filas observadas.
        for _ in range(5):
            for j in range(len(indices)):
                otros = [k for k in range(len(indices)) if k != j]
                observados = ~faltan[:, j]
                x = valores[np.ix_(observados, otros)]
                y = valores[observados, j]
                centro = x.mean(axis=0)
                escala = x.std(axis=0)
                escala[escala == 0] = 1
                x = (x - centro) / escala
                media_y = float(y.mean())
                coef = np.linalg.solve(x.T @ x + np.eye(len(otros)), x.T @ (y - media_y))
                pesos = coef / escala
                intercepto = media_y - float(centro @ pesos)
                valores[faltan[:, j], j] = valores[np.ix_(faltan[:, j], otros)] @ pesos + intercepto
                pasos.append([j, otros, pesos.tolist(), intercepto])
    return {"indices": indices, "medianas": medianas.tolist(), "pasos": pasos}


def ajustar(X, features, variante):
    if variante not in VARIANTES:
        raise ValueError(f"Variante de faltantes desconocida: {variante}")
    if variante == "control":
        return None
    return _estado_ridge(X, features) if variante == "ridge" else {}


def transformar(X, features, estado):
    if estado is None:
        return X, features
    n = len(features)
    salida = np.empty((len(X), 2 * n), dtype=X.dtype)
    salida[:, :n] = X
    np.isnan(X, out=salida[:, n:])
    if estado.get("indices"):
        indices = estado["indices"]
        valores = X[:, indices].astype(np.float64)
        faltan = ~np.isfinite(valores)
        valores = np.where(faltan, estado["medianas"], valores)
        for j, otros, pesos, intercepto in estado["pasos"]:
            valores[faltan[:, j], j] = valores[np.ix_(faltan[:, j], otros)] @ pesos + intercepto
        salida[:, indices] = valores
    return salida, [*features, *(f"ausencia_{nombre}" for nombre in features)]
