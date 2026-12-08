"""Compara A, B y C con y sin BAJA+3 sobre 202001–202006.

Usa un CHURN_HOME de laboratorio con una base preparada hasta junio de 2020,
las variables crudo/rank y el histórico. Del CSV crudo solo lee los IDs de
julio y agosto para medir retrospectivamente mayo y junio.

    uv run --with optuna python experimentos/targets_estrategias.py \
        --dataset /ruta/competencia_02_crudo.csv.gz --salida estrategias_targets.csv

Por defecto conserva las semillas de config.yaml. --semillas 1 sirve para una
corrida preliminar. La métrica usa el corte fijo y el premio de BAJA+2.
"""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np

from churn.config import CFG, NUM_THREADS, P, rango, sumar
from churn.datos import archivo_historia, cargar_variables
from churn.db import get_meta
from churn.estrategias import Estrategia, construir_dataset, entrenar_modelos
from churn.ganancia import auc, curva
from churn.lab import ganancia_en, log
from targets import B2, B3, clase_tres_meses

MESES = rango(202001, 202006)


def meses_entrenamiento(estrategia, mes):
    if not estrategia.reentrena:
        return rango(*CFG["modelo"]["meses_congelado"])
    ultimo = sumar(mes, -3)
    return rango(sumar(ultimo, 1 - estrategia.cfg["ventana_meses"]), ultimo)


def presencia_evaluacion(con, dataset):
    """Las fotos posteriores a junio se usan exclusivamente en la métrica."""
    con.execute(
        """
        CREATE TEMP TABLE presencia_futura AS
        SELECT DISTINCT CAST(numero_de_cliente AS BIGINT) AS cliente, CAST(foto_mes AS INTEGER) AS mes
        FROM read_csv(?, sample_size=20000)
        WHERE foto_mes IN (202007, 202008)
        """,
        [str(dataset)],
    )
    meses = con.execute("SELECT DISTINCT mes FROM presencia_futura ORDER BY mes").fetchall()
    if meses != [(202007,), (202008,)]:
        raise ValueError("El dataset debe incluir julio y agosto de 2020 para medir mayo y junio")


def clientes_mes(con, mes):
    if mes > 202006:
        return con.execute(
            "SELECT cliente FROM presencia_futura WHERE mes = ?", [mes],
        ).fetchnumpy()["cliente"]
    return con.execute(
        "SELECT DISTINCT CAST(numero_de_cliente AS BIGINT) AS cliente FROM read_parquet(?)",
        [str(archivo_historia(mes))],
    ).fetchnumpy()["cliente"]


def datos_entrenamiento(con, tipo, meses):
    ids, X, features = cargar_variables(tipo, meses)
    clases = con.execute(
        """SELECT numero_de_cliente, mes AS foto_mes, clase_ternaria
           FROM clase WHERE mes BETWEEN ? AND ?""", [meses[0], meses[-1]],
    ).df()
    filas = ids.merge(clases, on=["numero_de_cliente", "foto_mes"], how="left", sort=False, validate="one_to_one")
    if filas["clase_ternaria"].isna().any():
        raise ValueError(f"Faltan clases de entrenamiento en {meses}")
    clases = filas["clase_ternaria"].to_numpy(copy=True)
    for mes in meses:
        mascara = filas["foto_mes"].to_numpy() == mes
        if not mascara.any():
            raise ValueError(f"No hay variables para entrenar en {mes}")
        clases[mascara] = clase_tres_meses(mes, filas.loc[mascara, "numero_de_cliente"].to_numpy(), clases[mascara])
    return X, features, clases


def entrenar(con, estrategia, meses, limite_semillas):
    X, features, clases = datos_entrenamiento(con, estrategia.tipo, meses)
    cfg = estrategia.cfg_entrenamiento()
    if limite_semillas is not None:
        cfg["semillas"] = cfg["semillas"][:limite_semillas]
    dataset = construir_dataset(X, np.isin(clases, estrategia.positivos), features, free_raw_data=True)
    del X
    modelos = {}
    for variante, positivos in (
        ("control", estrategia.positivos),
        ("con_baja3", [*estrategia.positivos, B3]),
    ):
        inicio = perf_counter()
        # El muestreo de B usa las mismas filas en las dos variantes.
        boosters, _, _ = entrenar_modelos(None, np.isin(clases, positivos), clases, cfg, dtrain=dataset)
        modelos[variante] = boosters, perf_counter() - inicio
        log(f"{estrategia.nombre} {variante}: entrenado con {meses[0]}–{meses[-1]}")
    return features, modelos


def evaluar(con, estrategia, mes, meses, paquete, fraccion):
    features, modelos = paquete
    ids, X, _ = cargar_variables(estrategia.tipo, [mes], features=features)
    clientes = ids["numero_de_cliente"].to_numpy()
    presente1 = np.isin(clientes, clientes_mes(con, sumar(mes, 1)))
    presente2 = np.isin(clientes, clientes_mes(con, sumar(mes, 2)))
    baja2 = presente1 & ~presente2
    baja1_o_baja2 = ~(presente1 & presente2)
    envios = round(fraccion * len(clientes))
    for variante, (boosters, segundos_entrenar) in modelos.items():
        inicio = perf_counter()
        score = np.mean([m.predict(X, num_threads=NUM_THREADS) for m in boosters.values()], axis=0)
        ganancia = ganancia_en(curva(baja2, score), envios)
        log(f"{estrategia.nombre} {variante} {mes}: {ganancia:.2f} M")
        yield {
            "estrategia": estrategia.nombre, "variante": variante, "mes": mes,
            "meses_train": " ".join(map(str, meses)), "envios": envios, "baja2": int(baja2.sum()),
            "ganancia_fija": ganancia, "auc_baja2": auc(baja2, score),
            "auc_baja1_o_baja2": auc(baja1_o_baja2, score),
            "semillas": " ".join(map(str, boosters)),
            "segundos_entrenar": segundos_entrenar, "segundos_predecir": perf_counter() - inicio,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--estrategias", nargs="+", choices=("A", "B", "C"), default=("A", "B", "C"))
    parser.add_argument("--meses", nargs="+", type=int, choices=MESES, default=MESES)
    parser.add_argument("--semillas", type=int)
    args = parser.parse_args()
    if args.semillas is not None and args.semillas < 1:
        parser.error("--semillas debe ser mayor que cero")
    if args.salida.exists():
        parser.error(f"El archivo ya existe: {args.salida}")
    estrategias = [Estrategia(n, CFG["estrategias"][n]) for n in dict.fromkeys(args.estrategias)]
    meses_eval = sorted(set(args.meses))
    with duckdb.connect(str(P.db), read_only=True) as con, args.salida.open("x", newline="", encoding="utf-8") as archivo:
        if max(meses_eval) >= 202005:
            presencia_evaluacion(con, args.dataset)
        fraccion = get_meta(con, "fraccion_envios")
        if fraccion is None:
            raise ValueError("Falta la fracción de envíos en la base del pipeline")
        writer = None
        for estrategia in estrategias:
            congelado = None
            for mes in meses_eval:
                meses = meses_entrenamiento(estrategia, mes)
                if estrategia.reentrena:
                    paquete = entrenar(con, estrategia, meses, args.semillas)
                else:
                    if congelado is None:
                        congelado = entrenar(con, estrategia, meses, args.semillas)
                    paquete = congelado
                control, variante = evaluar(con, estrategia, mes, meses, paquete, fraccion)
                control["delta_vs_control"] = 0.0
                variante["delta_vs_control"] = variante["ganancia_fija"] - control["ganancia_fija"]
                if writer is None:
                    writer = csv.DictWriter(archivo, fieldnames=list(control))
                    writer.writeheader()
                writer.writerows((control, variante))
                archivo.flush()
                del paquete


if __name__ == "__main__":
    main()
