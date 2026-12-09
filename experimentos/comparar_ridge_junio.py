"""Compara Ridge y el manejo original de faltantes al puntuar junio de 2020."""
import argparse
import importlib.util
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd

from churn.config import CFG, NUM_THREADS, P, rango
from churn.datos import archivo_historia, cargar_variables
from churn.db import get_meta
from churn.estrategias import Estrategia, construir_dataset, entrenar_modelos
from churn.ganancia import G_BAJA2, G_OTRO, auc, enviar_top
from churn.lab import log

MESES = rango(201911, 202004)
JUNIO = 202006


def cargar_ridge(ruta):
    spec = importlib.util.spec_from_file_location("faltantes_original", ruta)
    if spec is None or spec.loader is None:
        raise ImportError(f"No se pudo cargar {ruta}")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def presencia(con, ids, mes):
    vistos = con.execute(
        "SELECT DISTINCT numero_de_cliente FROM read_parquet(?)", [str(archivo_historia(mes))],
    ).fetchnumpy()["numero_de_cliente"]
    return np.isin(ids, vistos)


def evaluar(modelos, X, baja2, baja1_o_baja2, fraccion, nombre, segundos, filas):
    scores = {s: modelo.predict(X, num_threads=NUM_THREADS) for s, modelo in modelos.items()}
    scores["ensamble"] = np.mean(list(scores.values()), axis=0)
    resultados = []
    for semilla, score in scores.items():
        _, enviar = enviar_top(score, fraccion)
        seleccion = enviar.astype(bool)
        aciertos = int(baja2[seleccion].sum())
        envios = int(seleccion.sum())
        resultados.append({
            "mes": JUNIO, "variante": nombre, "semilla": semilla, "envios": envios,
            "baja2_contactadas": aciertos, "ganancia_fija": aciertos * G_BAJA2 + (envios - aciertos) * G_OTRO,
            "auc_baja2": auc(baja2, score), "auc_baja1_o_baja2": auc(baja1_o_baja2, score),
            "segundos_entrenar": segundos,
            "hash_filas": "" if semilla == "ensamble" else filas[str(semilla)]["hash"],
        })
    return resultados


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ridge-modulo", type=Path, required=True)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    ridge = cargar_ridge(args.ridge_modulo)
    estrategia = Estrategia("B", CFG["estrategias"]["B"])
    cfg = estrategia.cfg_entrenamiento()
    ids, X, features = cargar_variables(estrategia.tipo, MESES)
    ids_junio, X_junio, _ = cargar_variables(estrategia.tipo, [JUNIO], features=features)
    with duckdb.connect(str(P.db), read_only=True) as con:
        clases = con.execute(
            """SELECT numero_de_cliente, mes AS foto_mes, clase_ternaria
               FROM clase WHERE mes BETWEEN ? AND ?""",
            [MESES[0], MESES[-1]],
        ).df()
        filas = ids.merge(clases, on=["numero_de_cliente", "foto_mes"], how="left", validate="one_to_one")
        if filas["clase_ternaria"].isna().any() or set(filas["foto_mes"]) != set(MESES):
            raise ValueError("Faltan clases de entrenamiento")
        fraccion = get_meta(con, "fraccion_envios")
        if fraccion is None:
            raise ValueError("Falta la fracción de envíos")
        clientes = ids_junio["numero_de_cliente"].to_numpy()
        julio = presencia(con, clientes, 202007)
        agosto = presencia(con, clientes, 202008)

    clase = filas["clase_ternaria"].to_numpy()
    y = np.isin(clase, estrategia.positivos)
    resultados = []
    hashes_control = None
    with args.salida.open("x", encoding="utf-8", newline="") as archivo:
        for i, nombre in enumerate(("control", "ridge")):
            inicio = perf_counter()
            estado = ridge.ajustar(X, features, nombre)
            X_train, columnas = ridge.transformar(X, features, estado)
            if nombre == "ridge":
                del X
            dataset = construir_dataset(X_train, y, columnas, free_raw_data=True)
            del X_train
            modelos, _, filas_train = entrenar_modelos(None, y, clase, cfg, dtrain=dataset)
            duracion = perf_counter() - inicio
            del dataset
            hashes = {s: datos["hash"] for s, datos in filas_train.items()}
            if hashes_control is None:
                hashes_control = hashes
            elif hashes_control != hashes:
                raise ValueError("Las variantes usaron filas de entrenamiento distintas")
            X_score, _ = ridge.transformar(X_junio, features, estado)
            nuevas = evaluar(modelos, X_score, julio & ~agosto, ~(julio & agosto), fraccion,
                             nombre, duracion, filas_train)
            resultados.extend(nuevas)
            pd.DataFrame(nuevas).to_csv(archivo, header=i == 0, index=False)
            archivo.flush()
            log(f"{nombre}: {nuevas[-1]['ganancia_fija']:.2f} M con {len(modelos)} semillas")
            del modelos, X_score
    tabla = pd.DataFrame(resultados)
    print(tabla.pivot(index="semilla", columns="variante", values="ganancia_fija").to_string())


if __name__ == "__main__":
    main()
