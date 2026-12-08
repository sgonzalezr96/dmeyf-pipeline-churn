"""Extiende la comparación de reordenamiento de B a enero–junio de 2020."""
import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from churn.config import CFG, NUM_THREADS, P, rango
from churn.datos import cargar_variables
from churn.db import get_meta
from churn.estrategias import Estrategia
from reordenar_b import evaluar, puntuar
from targets_estrategias import datos_entrenamiento, meses_entrenamiento
from validar_pesos_b import ajustar, preparar_evaluacion


def puntuar_baja3(con, estrategia, mes):
    meses = meses_entrenamiento(estrategia, mes)
    datos = datos_entrenamiento(con, estrategia.tipo, meses)
    features, modelos = ajustar(estrategia, datos, {"baja3_t3": 1.0})
    del datos
    ids, X, _ = cargar_variables(estrategia.tipo, [mes], features=features)
    boosters, _ = modelos["baja3_t3"]
    return pd.DataFrame({
        "numero_de_cliente": ids["numero_de_cliente"],
        "score_t3": np.mean([modelo.predict(X, num_threads=NUM_THREADS) for modelo in boosters.values()], axis=0),
    })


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
        with args.salida.open("x", encoding="utf-8", newline="") as salida:
            for mes in rango(202001, 202006):
                mario = puntuar(con, estrategia, mes)
                baja3 = puntuar_baja3(con, estrategia, mes)
                data = mario.merge(baja3, on="numero_de_cliente", validate="one_to_one")
                if len(data) != len(mario) or len(data) != len(baja3):
                    raise ValueError(f"Distinta población puntuada en {mes}")
                evaluar(con, mes, data, fraccion).to_csv(salida, header=mes == 202001, index=False)
                salida.flush()


if __name__ == "__main__":
    main()
