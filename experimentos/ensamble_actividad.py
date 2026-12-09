"""Explora si un modelo de actividad aporta señal al ranking de B."""
import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from churn.config import CFG, NUM_THREADS, P, rango, sumar
from churn.datos import archivo_historia, cargar_variables
from churn.db import get_meta
from churn.estrategias import Estrategia, construir_dataset, entrenar_modelos
from churn.ganancia import G_BAJA2, G_OTRO, auc
from churn.lab import log

ACTIVIDAD = (
    "ctrx_quarter", "active_quarter", "ctarjeta_visa_transacciones",
    "ctarjeta_master_transacciones", "ctarjeta_debito_transacciones",
    "chomebanking_transacciones", "cmobile_app_trx", "catm_trx",
    "ccajas_transacciones", "ccallcenter_transacciones", "cpayroll_trx",
    "cproductos", "mcuentas_saldo",
)
SUFIJOS = ("", "_lag1", "_lag2", "_delta1", "_delta2", "_max6", "_rango6", "_pend4", "_relc1")


def clientes_mes(con, mes):
    return con.execute(
        "SELECT DISTINCT numero_de_cliente FROM read_parquet(?)", [str(archivo_historia(mes))],
    ).fetchnumpy()["numero_de_cliente"]


def reordenar(score_base, mezcla, k):
    orden = np.argsort(-score_base, kind="stable")
    banda = round(0.10 * k)
    inicio, fin = max(0, k - banda), min(len(orden), k + banda)
    candidatos = orden[inicio:fin]
    orden[inicio:fin] = candidatos[np.argsort(-mezcla[candidatos], kind="stable")]
    score = np.empty(len(orden), dtype=int)
    score[orden] = np.arange(len(orden), 0, -1)
    return score


def datos_entrenamiento(con, meses):
    ids, X, features = cargar_variables("rank", meses)
    clases = con.execute(
        "SELECT numero_de_cliente, mes AS foto_mes, clase_ternaria FROM clase WHERE mes BETWEEN ? AND ?",
        [meses[0], meses[-1]],
    ).df()
    filas = ids.merge(clases, on=["numero_de_cliente", "foto_mes"], how="left", validate="one_to_one")
    if filas["clase_ternaria"].isna().any() or set(filas["foto_mes"]) != set(meses):
        raise ValueError(f"Faltan clases de entrenamiento para {meses}")
    return X, features, filas["clase_ternaria"].to_numpy()


def entrenar(estrategia, X, features, clase):
    y = np.isin(clase, estrategia.positivos)
    dataset = construir_dataset(X, y, features, free_raw_data=True)
    modelos, _, _ = entrenar_modelos(None, y, clase, estrategia.cfg_entrenamiento(), dtrain=dataset)
    return modelos


def predecir(modelos, X):
    return np.mean([m.predict(X, num_threads=NUM_THREADS) for m in modelos.values()], axis=0)


def medir_mes(con, estrategia, mes, fraccion):
    meses = rango(max(201903, sumar(mes, -7)), sumar(mes, -2))
    X, features, clase = datos_entrenamiento(con, meses)
    buscadas = {nombre + sufijo for nombre in ACTIVIDAD for sufijo in SUFIJOS}
    ix = [i for i, campo in enumerate(features) if campo in buscadas]
    if not set(ACTIVIDAD) <= set(features):
        raise ValueError("Faltan variables de actividad en el histórico del main")
    reducidas = [features[i] for i in ix]
    original = entrenar(estrategia, X, features, clase)
    auxiliar = entrenar(estrategia, X[:, ix], reducidas, clase)
    del X, clase
    ids, Xt, _ = cargar_variables(estrategia.tipo, [mes], features=features)
    base = predecir(original, Xt)
    aux = predecir(auxiliar, Xt[:, ix])
    rank_base = pd.Series(base).rank(pct=True).to_numpy()
    rank_aux = pd.Series(aux).rank(pct=True).to_numpy()
    k = round(fraccion * len(base))
    clientes = ids["numero_de_cliente"].to_numpy()
    baja2 = np.isin(clientes, clientes_mes(con, sumar(mes, 1))) & ~np.isin(
        clientes, clientes_mes(con, sumar(mes, 2)),
    )
    resultados = []
    scores = {
        "b_original": base,
        "aux_actividad": aux,
        "b_reordena_50_50": reordenar(base, (rank_base + rank_aux) / 2, k),
        "b_reordena_75_25": reordenar(base, 0.75 * rank_base + 0.25 * rank_aux, k),
    }
    seleccion_base = np.argsort(-base, kind="stable")[:k]
    for nombre, score in scores.items():
        seleccion = np.argsort(-score, kind="stable")[:k]
        aciertos = int(baja2[seleccion].sum())
        ganancia = aciertos * G_BAJA2 + (k - aciertos) * G_OTRO
        resultados.append({"mes": mes, "mes_con_clase": sumar(mes, 2), "variante": nombre,
                           "envios": k, "baja2_contactadas": aciertos,
                           "ganancia_fija": ganancia, "auc_baja2": auc(baja2, score),
                           "cambiados_vs_b": len(np.setdiff1d(seleccion, seleccion_base)),
                           "variables_aux": len(reducidas)})
        log(f"{mes} {nombre}: {ganancia:.2f} M")
    tabla = pd.DataFrame(resultados)
    tabla["delta_vs_b"] = tabla["ganancia_fija"] - tabla.iloc[0]["ganancia_fija"]
    return tabla


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--meses", nargs="+", type=int, choices=rango(201906, 202004),
                        default=rango(201906, 201910))
    args = parser.parse_args()
    cfg = dict(CFG["estrategias"]["B"])
    cfg["semillas"] = cfg["semillas"][:3]
    estrategia = Estrategia("B", cfg)
    with duckdb.connect(str(P.db), read_only=True) as con, args.salida.open("x", encoding="utf-8", newline="") as salida:
        fraccion = get_meta(con, "fraccion_envios")
        if fraccion is None:
            raise ValueError("Falta la fracción de envíos")
        log(f"B y auxiliar con las mismas {len(estrategia.semillas)} semillas")
        for i, mes in enumerate(sorted(set(args.meses))):
            medir_mes(con, estrategia, mes, fraccion).to_csv(salida, header=i == 0, index=False)
            salida.flush()


if __name__ == "__main__":
    main()
