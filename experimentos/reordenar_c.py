"""Compara el reordenamiento cerca del corte en C con BAJA+3 en peso 0,5 y mezclas 50/50 y 75/25."""
import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from churn.config import CFG, NUM_THREADS, P, rango, sumar
from churn.datos import cargar_variables
from churn.db import get_meta
from churn.estrategias import Estrategia
from churn.ganancia import G_BAJA2, G_OTRO, auc
from reordenar_b import reordenar
from targets_estrategias import clientes_mes, datos_entrenamiento, log, meses_entrenamiento
from validar_pesos_b import ajustar, preparar_evaluacion


def evaluar_mes(con, estrategia, paquete, mes, fraccion):
    features, modelos = paquete
    ids, X, _ = cargar_variables(estrategia.tipo, [mes], features=features)
    clientes = ids["numero_de_cliente"].to_numpy()
    presente1 = np.isin(clientes, clientes_mes(con, sumar(mes, 1)))
    presente2 = np.isin(clientes, clientes_mes(con, sumar(mes, 2)))
    baja2 = presente1 & ~presente2
    baja1_o_baja2 = ~(presente1 & presente2)

    scores = {}
    for nombre, (boosters, _) in modelos.items():
        scores[nombre] = np.mean([m.predict(X, num_threads=NUM_THREADS) for m in boosters.values()], axis=0)
    control = scores["c_original"]
    baja3 = scores["c_baja3_peso_05"]
    ranking_control = pd.Series(control).rank(pct=True).to_numpy()
    ranking_baja3 = pd.Series(baja3).rank(pct=True).to_numpy()
    k = round(fraccion * len(clientes))
    for sufijo, peso_base in (("50_50", 0.5), ("75_25", 0.75)):
        peso_auxiliar = 1 - peso_base
        scores[f"original_base_{sufijo}"] = reordenar(
            control, peso_base * ranking_control + peso_auxiliar * ranking_baja3, k,
        )
        scores[f"baja3_base_{sufijo}"] = reordenar(
            baja3, peso_base * ranking_baja3 + peso_auxiliar * ranking_control, k,
        )
    filas = []
    for nombre, score in scores.items():
        selec = np.argsort(-score, kind="stable")[:k]
        ganancia = int(baja2[selec].sum()) * (G_BAJA2 - G_OTRO) + k * G_OTRO
        filas.append({"mes": mes, "variante": nombre, "envios": k, "ganancia_fija": ganancia,
                      "auc_baja2": auc(baja2, score), "auc_baja1_o_baja2": auc(baja1_o_baja2, score)})
        log(f"{mes} {nombre}: {ganancia:.2f} M")
    tabla = pd.DataFrame(filas)
    tabla["delta_vs_c_original"] = tabla["ganancia_fija"] - filas[0]["ganancia_fija"]
    return tabla


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()

    estrategia = Estrategia("C", CFG["estrategias"]["C"])
    with duckdb.connect(str(P.db), read_only=True) as con:
        preparar_evaluacion(con, args.dataset)
        fraccion = get_meta(con, "fraccion_envios")
        if fraccion is None:
            raise ValueError("Falta la fracción de envíos en la base")
        with args.salida.open("x", encoding="utf-8", newline="") as salida:
            meses = meses_entrenamiento(estrategia, 202001)
            datos = datos_entrenamiento(con, estrategia.tipo, meses)
            paquete = ajustar(estrategia, datos, {"c_original": None, "c_baja3_peso_05": 0.5})
            del datos
            log(f"C: ambas variantes entrenadas con {meses[0]}–{meses[-1]}")
            for mes in rango(202001, 202009):
                evaluar_mes(con, estrategia, paquete, mes, fraccion).to_csv(salida, header=mes == 202001, index=False)
                salida.flush()


if __name__ == "__main__":
    main()
