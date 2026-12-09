"""Evalúa un auxiliar de actividad para A o C con modelos congelados."""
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
from churn.lab import log
from ensamble_actividad import ACTIVIDAD, SUFIJOS, clientes_mes, entrenar, reordenar


def ajustar_par(con, estrategia):
    meses = rango(*CFG["modelo"]["meses_congelado"])
    ids, X, features = cargar_variables(estrategia.tipo, meses)
    clases = con.execute(
        "SELECT numero_de_cliente, mes AS foto_mes, clase_ternaria FROM clase WHERE mes BETWEEN ? AND ?",
        [meses[0], meses[-1]],
    ).df()
    filas = ids.merge(clases, on=["numero_de_cliente", "foto_mes"], how="left", validate="one_to_one")
    if filas["clase_ternaria"].isna().any() or set(filas["foto_mes"]) != set(meses):
        raise ValueError(f"Faltan clases de entrenamiento para {meses}")
    buscadas = {nombre + sufijo for nombre in ACTIVIDAD for sufijo in SUFIJOS}
    ix = [i for i, campo in enumerate(features) if campo in buscadas]
    if not set(ACTIVIDAD) <= set(features):
        raise ValueError("Faltan variables de actividad")
    clase = filas["clase_ternaria"].to_numpy()
    log(f"{estrategia.nombre} original: entrenamiento {meses[0]}–{meses[-1]}")
    original = entrenar(estrategia, X, features, clase)
    log(f"{estrategia.nombre} auxiliar: {len(ix)} variables")
    auxiliar = entrenar(estrategia, X[:, ix], [features[i] for i in ix], clase)
    return features, ix, original, auxiliar


def evaluar_mes(con, estrategia, mes, fraccion, paquete):
    features, ix, original, auxiliar = paquete
    ids, X, _ = cargar_variables(estrategia.tipo, [mes], features=features)
    X_aux = X[:, ix]
    score_base = {s: m.predict(X, num_threads=NUM_THREADS) for s, m in original.items()}
    score_aux = {s: m.predict(X_aux, num_threads=NUM_THREADS) for s, m in auxiliar.items()}
    score_base["ensamble"] = np.mean(list(score_base.values()), axis=0)
    score_aux["ensamble"] = np.mean(list(score_aux.values()), axis=0)
    clientes = ids["numero_de_cliente"].to_numpy()
    baja2 = np.isin(clientes, clientes_mes(con, sumar(mes, 1))) & ~np.isin(
        clientes, clientes_mes(con, sumar(mes, 2)),
    )
    k = round(fraccion * len(clientes))
    resultados = []
    for semilla, base in score_base.items():
        aux = score_aux[semilla]
        rb = pd.Series(base).rank(pct=True).to_numpy()
        ra = pd.Series(aux).rank(pct=True).to_numpy()
        variantes = {
            "original": base, "aux_actividad": aux,
            "reordenado_50_50": reordenar(base, (rb + ra) / 2, k),
            "reordenado_75_25": reordenar(base, 0.75 * rb + 0.25 * ra, k),
        }
        ganancias = {}
        for nombre, score in variantes.items():
            selec = np.argsort(-score, kind="stable")[:k]
            aciertos = int(baja2[selec].sum())
            ganancias[nombre] = aciertos * G_BAJA2 + (k - aciertos) * G_OTRO
            resultados.append({"estrategia": estrategia.nombre, "mes": mes, "mes_con_clase": sumar(mes, 2),
                               "semilla": semilla, "variante": nombre, "envios": k,
                               "ganancia_fija": ganancias[nombre], "auc_baja2": auc(baja2, score),
                               "delta_vs_original": ganancias[nombre] - ganancias["original"]})
        if semilla == "ensamble":
            log(f"{estrategia.nombre} {mes} ensamble: {ganancias}")
    return pd.DataFrame(resultados)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estrategia", choices=("A", "C"), required=True)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    cfg = dict(CFG["estrategias"][args.estrategia])
    cfg["semillas"] = cfg["semillas"][:5]
    estrategia = Estrategia(args.estrategia, cfg)
    with duckdb.connect(str(P.db), read_only=True) as con, args.salida.open("x", encoding="utf-8", newline="") as salida:
        fraccion = get_meta(con, "fraccion_envios")
        if fraccion is None:
            raise ValueError("Falta la fracción de envíos")
        paquete = ajustar_par(con, estrategia)
        for i, mes in enumerate((201912, *rango(202001, 202004))):
            evaluar_mes(con, estrategia, mes, fraccion, paquete).to_csv(salida, header=i == 0, index=False)
            salida.flush()


if __name__ == "__main__":
    main()
