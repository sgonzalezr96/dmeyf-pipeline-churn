"""Compara ambos sentidos del reordenamiento de B cerca del corte."""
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
from targets_estrategias import clientes_mes, log
from validar_pesos_b import ajustar, datos_produccion, preparar_evaluacion


def reordenar(score_base, mezcla, k):
    orden = np.argsort(-score_base, kind="stable")
    banda = round(0.10 * k)
    inicio, fin = max(0, k - banda), min(len(orden), k + banda)
    candidatos = orden[inicio:fin]
    orden[inicio:fin] = candidatos[np.argsort(-mezcla[candidatos], kind="stable")]
    score = np.empty(len(orden), dtype=int)
    score[orden] = np.arange(len(orden), 0, -1)
    return score


def puntuar(con, estrategia, mes):
    hasta = sumar(mes, -2)
    meses = rango(sumar(hasta, 1 - estrategia.cfg["ventana_meses"]), hasta)
    datos = datos_produccion(con, estrategia.tipo, meses)
    features, modelos = ajustar(estrategia, datos, {"produccion_t2": None})
    del datos
    ids, X, _ = cargar_variables(estrategia.tipo, [mes], features=features)
    boosters, _ = modelos["produccion_t2"]
    return pd.DataFrame({
        "numero_de_cliente": ids["numero_de_cliente"],
        "score_t2": np.mean([m.predict(X, num_threads=NUM_THREADS) for m in boosters.values()], axis=0),
    })


def evaluar(con, mes, data, fraccion):
    ids = data.numero_de_cliente.to_numpy()
    p1 = np.isin(ids, clientes_mes(con, sumar(mes, 1)))
    p2 = np.isin(ids, clientes_mes(con, sumar(mes, 2)))
    baja2 = p1 & ~p2
    k = round(fraccion * len(data))
    t2 = data.score_t2.to_numpy()
    t3 = data.score_t3.to_numpy()
    mezcla = (data.score_t2.rank(pct=True) + data.score_t3.rank(pct=True)).to_numpy() / 2
    variantes = {
        "mario_t2": t2, "baja3_t3": t3,
        "mario_base_reordenado": reordenar(t2, mezcla, k),
        "baja3_base_reordenada": reordenar(t3, mezcla, k),
    }
    filas = []
    for nombre, score in variantes.items():
        seleccion = np.argsort(-score, kind="stable")[:k]
        aciertos = int(baja2[seleccion].sum())
        ganancia = aciertos * G_BAJA2 + (k - aciertos) * G_OTRO
        filas.append({"mes": mes, "variante": nombre, "envios": k,
                      "baja2_contactadas": aciertos, "ganancia_fija": ganancia,
                      "auc_baja2": auc(baja2, score)})
        log(f"{mes} {nombre}: {ganancia:.2f} M")
    return pd.DataFrame(filas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--scores-baja3", type=Path, required=True)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    estrategia = Estrategia("B", CFG["estrategias"]["B"])
    with duckdb.connect(str(P.db), read_only=True) as con:
        preparar_evaluacion(con, args.dataset)
        fraccion = get_meta(con, "fraccion_envios")
        if fraccion is None:
            raise ValueError("Falta la fracción de envíos en la base")
        with args.salida.open("x", encoding="utf-8", newline="") as salida:
            for mes in rango(202007, 202009):
                mario = puntuar(con, estrategia, mes)
                auxiliar = pd.read_csv(args.scores_baja3 / f"con_baja3_{mes}.csv",
                                       usecols=["numero_de_cliente", "probabilidad"])
                auxiliar = auxiliar.rename(columns={"probabilidad": "score_t3"})
                data = mario.merge(auxiliar, on="numero_de_cliente", validate="one_to_one")
                if len(data) != len(mario) or len(data) != len(auxiliar):
                    raise ValueError(f"Distinta población puntuada en {mes}")
                evaluar(con, mes, data, fraccion).to_csv(salida, header=mes == 202007, index=False)
                salida.flush()


if __name__ == "__main__":
    main()
