"""Compara dos cambios contra la B desplegable del main de Mario."""
import argparse
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd

from churn.config import CFG, NUM_THREADS, P, rango, sumar
from churn.datos import calcular_variables, cargar_variables
from churn.db import get_meta
from churn.estrategias import Estrategia, construir_dataset, entrenar_modelos
from churn.ganancia import G_BAJA2, G_OTRO, auc
from reordenar_b import reordenar
from targets import B2
from targets_estrategias import clientes_mes, datos_entrenamiento, log, meses_entrenamiento
from validar_pesos_b import ajustar, datos_produccion, preparar_evaluacion


def entrenar_t2(con, estrategia, mes):
    ultimo = sumar(mes, -2)
    meses = rango(sumar(ultimo, 1 - estrategia.cfg["ventana_meses"]), ultimo)
    X, features, clases = datos_produccion(con, estrategia.tipo, meses)
    Xbin = construir_dataset(X, np.isin(clases, estrategia.positivos), features, free_raw_data=True)
    del X
    modelos = {}
    for nombre, positivos in (("mario_t2", estrategia.positivos), ("solo_baja2_t2", (B2,))):
        inicio = perf_counter()
        modelos[nombre], _, _ = entrenar_modelos(
            None, np.isin(clases, positivos), clases, estrategia.cfg_entrenamiento(), dtrain=Xbin,
        )
        log(f"{mes} {nombre} entrenado en {perf_counter() - inicio:.0f} s")
    return features, modelos


def promediar(modelos, X):
    return np.mean([modelo.predict(X, num_threads=NUM_THREADS) for modelo in modelos.values()], axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--meses", nargs="+", type=int, choices=rango(202001, 202009),
                        default=rango(202007, 202009))
    args = parser.parse_args()
    estrategia = Estrategia("B", CFG["estrategias"]["B"])
    eval_meses = sorted(set(args.meses))
    with duckdb.connect(str(P.db), read_only=True) as con:
        con.execute(f"SET threads = {NUM_THREADS}")
        preparar_evaluacion(con, args.dataset)
        fraccion = get_meta(con, "fraccion_envios")
        if fraccion is None:
            raise ValueError("Falta la fracción de envíos")
        inicio_variables = meses_entrenamiento(estrategia, eval_meses[0])[0]
        log(f"Generando las variables del main de {inicio_variables} a {eval_meses[-1]}")
        calcular_variables(con, rango(inicio_variables, eval_meses[-1]))
        log(f"Evaluando {len(eval_meses)} meses con {len(estrategia.semillas)} semillas")
        with args.salida.open("x", encoding="utf-8", newline="") as archivo:
            for mes in eval_meses:
                features, modelos = entrenar_t2(con, estrategia, mes)
                meses_t3 = meses_entrenamiento(estrategia, mes)
                features_t3, auxiliares = ajustar(
                    estrategia, datos_entrenamiento(con, estrategia.tipo, meses_t3), {"baja3": 0.5},
                )
                if features != features_t3:
                    raise ValueError("Las variantes deben usar las mismas variables")
                ids, X, _ = cargar_variables(estrategia.tipo, [mes], features=features)
                score = {nombre: promediar(booster, X) for nombre, booster in modelos.items()}
                score["baja3_t3"] = promediar(auxiliares["baja3"][0], X)
                del modelos, auxiliares, X
                clientes = ids["numero_de_cliente"].to_numpy()
                k = round(fraccion * len(clientes))
                rank_mario = pd.Series(score["mario_t2"]).rank(pct=True).to_numpy()
                rank_aux = pd.Series(score["baja3_t3"]).rank(pct=True).to_numpy()
                for nombre, peso in (("mario_reordena_50_50", 0.5), ("mario_reordena_75_25", 0.75)):
                    score[nombre] = reordenar(score["mario_t2"], peso * rank_mario + (1 - peso) * rank_aux, k)
                pd.DataFrame({"numero_de_cliente": clientes, **score}).to_parquet(
                    args.salida.parent / f"scores_{mes}.parquet", index=False,
                )
                p1 = np.isin(clientes, clientes_mes(con, sumar(mes, 1)))
                p2 = np.isin(clientes, clientes_mes(con, sumar(mes, 2)))
                baja2 = p1 & ~p2
                resultados = []
                for nombre, ranking in score.items():
                    seleccion = np.argsort(-ranking, kind="stable")[:k]
                    bajas_contactadas = int(baja2[seleccion].sum())
                    ganancia = bajas_contactadas * G_BAJA2 + (k - bajas_contactadas) * G_OTRO
                    resultados.append({
                        "mes": mes, "mes_con_clase": sumar(mes, 2),
                        "observable_al_cierre_junio": sumar(mes, 2) <= 202006,
                        "variante": nombre, "envios": k, "baja2_contactadas": bajas_contactadas,
                        "ganancia_fija": ganancia, "auc_baja2": auc(baja2, ranking),
                        "auc_baja1_o_baja2": auc(~(p1 & p2), ranking),
                    })
                    log(f"{mes} {nombre}: {ganancia:.2f} M")
                tabla = pd.DataFrame(resultados)
                tabla["delta_vs_mario"] = tabla["ganancia_fija"] - tabla.iloc[0]["ganancia_fija"]
                tabla.to_csv(archivo, header=mes == eval_meses[0], index=False)
                archivo.flush()


if __name__ == "__main__":
    main()
