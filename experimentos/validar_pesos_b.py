"""Valida pesos de BAJA+3 y la referencia productiva de B en enero–septiembre de 2020.

Usar el estado aislado de la simulación, con el histórico y variables hasta
septiembre. Las fotos de octubre y noviembre se leen solo para evaluar.
"""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np

from churn.config import CFG, P, rango, sumar
from churn.datos import archivo_historia, cargar_variables
from churn.db import get_meta
from churn.estrategias import Estrategia, construir_dataset, entrenar_modelos
from targets import B3
from targets_estrategias import datos_entrenamiento, evaluar, meses_entrenamiento

MESES = rango(202001, 202009)
PESOS = {"baja3_peso_025": 0.25, "baja3_peso_05": 0.5}


def preparar_evaluacion(con, dataset):
    con.execute(
        """CREATE TEMP TABLE presencia_futura AS
           SELECT DISTINCT CAST(numero_de_cliente AS BIGINT) AS cliente, CAST(foto_mes AS INTEGER) AS mes
           FROM read_csv(?, sample_size=20000) WHERE foto_mes IN (202010, 202011)""",
        [str(dataset)],
    )
    for mes in rango(202007, 202009):
        con.execute(
            "INSERT INTO presencia_futura SELECT DISTINCT CAST(numero_de_cliente AS BIGINT), ? FROM read_parquet(?)",
            [mes, str(archivo_historia(mes))],
        )
    disponibles = {mes for mes, in con.execute("SELECT DISTINCT mes FROM presencia_futura").fetchall()}
    if disponibles != set(rango(202007, 202011)):
        raise ValueError(f"Fotos de evaluación incompletas: {sorted(disponibles)}")


def datos_produccion(con, tipo, meses):
    ids, X, features = cargar_variables(tipo, meses)
    clases = con.execute(
        """SELECT numero_de_cliente, mes AS foto_mes, clase_ternaria
           FROM clase WHERE mes BETWEEN ? AND ?""",
        [meses[0], meses[-1]],
    ).df()
    filas = ids.merge(clases, on=["numero_de_cliente", "foto_mes"], how="left", sort=False, validate="one_to_one")
    if filas["clase_ternaria"].isna().any() or set(filas["foto_mes"]) != set(meses):
        raise ValueError(f"Datos de entrenamiento incompletos: {meses}")
    return X, features, filas["clase_ternaria"].to_numpy()


def ajustar(estrategia, datos, variantes):
    X, features, clases = datos
    cfg = estrategia.cfg_entrenamiento()
    Xbin = construir_dataset(X, np.isin(clases, estrategia.positivos), features, free_raw_data=True)
    modelos = {}
    for nombre, peso in variantes.items():
        inicio = perf_counter()
        positivos = estrategia.positivos
        if peso is not None:
            positivos = [*positivos, B3]
            Xbin.set_weight(np.where(clases == B3, peso, 1.0).astype(np.float32))
        boost, _, _ = entrenar_modelos(None, np.isin(clases, positivos), clases, cfg, dtrain=Xbin)
        modelos[nombre] = boost, perf_counter() - inicio
    return features, modelos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    estrategia = Estrategia("B", CFG["estrategias"]["B"])
    with duckdb.connect(str(P.db), read_only=True) as con:
        preparar_evaluacion(con, args.dataset)
        fraccion = get_meta(con, "fraccion_envios")
        if fraccion is None:
            raise ValueError("Falta la fracción de envíos")
        with args.salida.open("x", encoding="utf-8", newline="") as archivo:
            writer = None
            for mes in MESES:
                meses_pesos = meses_entrenamiento(estrategia, mes)
                hasta = sumar(mes, -2)
                meses_prod = rango(sumar(hasta, 1 - estrategia.cfg["ventana_meses"]), hasta)
                comparaciones = (
                    (meses_pesos, datos_entrenamiento, PESOS),
                    (meses_prod, datos_produccion, {"produccion_t2": None}),
                )
                for meses, cargar, variantes in comparaciones:
                    datos = cargar(con, estrategia.tipo, meses)
                    modelos = ajustar(estrategia, datos, variantes)
                    del datos
                    for fila in evaluar(con, estrategia, mes, meses, modelos, fraccion):
                        fila["peso_baja3"] = variantes[fila["variante"]]
                        if writer is None:
                            writer = csv.DictWriter(archivo, fieldnames=list(fila))
                            writer.writeheader()
                        writer.writerow(fila)
                        archivo.flush()
                    del modelos


if __name__ == "__main__":
    main()
