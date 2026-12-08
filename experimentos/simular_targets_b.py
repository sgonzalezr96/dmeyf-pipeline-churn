"""Simula la llegada de julio, agosto y septiembre con las dos variantes de B.

Requiere una copia de laboratorio del estado al cierre de junio.
Genera las recomendaciones antes de medirlas con las fotos posteriores.
"""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from churn.config import CFG, NUM_THREADS, P, RAIZ, sumar
from churn.datos import cargar_variables
from churn.db import conectar, get_meta
from churn.estrategias import Estrategia
from churn.ganancia import G_BAJA2, G_OTRO, enviar_top
from churn.pipeline import paso_ingesta, paso_chequeos, paso_clase, paso_variables
from targets_estrategias import entrenar, meses_entrenamiento

MESES = (202007, 202008, 202009)


def sql_path(path):
    return "'" + str(path).replace("'", "''") + "'"


def exportar(con, archivo, carpeta):
    con.execute(
        "CREATE TEMP TABLE simulacion AS SELECT * FROM read_csv(?, sample_size=20000) "
        "WHERE foto_mes BETWEEN 202007 AND 202011",
        [str(archivo)],
    )
    disponibles = {mes for mes, in con.execute("SELECT DISTINCT foto_mes FROM simulacion").fetchall()}
    requeridos = set(MESES) | {202010, 202011}
    if requeridos - disponibles:
        raise ValueError(f"Faltan meses en el archivo: {sorted(requeridos - disponibles)}")
    columnas = [r[0] for r in con.execute("DESCRIBE simulacion").fetchall()]
    quitar = [c for c in columnas if c.lower() == "foto_mes" or c.lower().startswith("clase")]
    excluir = ", ".join('"' + c.replace('"', '""') + '"' for c in quitar)
    for mes in MESES:
        ruta = sql_path(carpeta / f"{mes}.csv")
        con.execute(f"COPY (SELECT * EXCLUDE ({excluir}) FROM simulacion WHERE foto_mes = {mes}) TO {ruta} (HEADER)")
    con.execute(
        "CREATE TEMP TABLE presencia AS SELECT DISTINCT CAST(numero_de_cliente AS BIGINT) AS cliente, "
        "foto_mes AS mes FROM simulacion WHERE foto_mes > 202007"
    )
    con.execute("DROP TABLE simulacion")


def predecir_mes(con, estrategia, mes, carpeta, fraccion):
    inicio = perf_counter()
    paso_ingesta(con, mes, carpeta / f"{mes}.csv")
    paso_chequeos(con, mes)
    paso_clase(con, mes)
    paso_variables(con, mes)
    segundos_preparacion = perf_counter() - inicio
    meses = meses_entrenamiento(estrategia, mes)
    features, variantes = entrenar(con, estrategia, meses, None)
    ids, X, _ = cargar_variables(estrategia.tipo, [mes], features=features)
    filas = []
    for variante, (modelos, segundos_entrenar) in variantes.items():
        inicio = perf_counter()
        score = np.mean([modelo.predict(X, num_threads=NUM_THREADS) for modelo in modelos.values()], axis=0)
        _, enviar = enviar_top(score, fraccion)
        recomendacion = pd.DataFrame({
            "numero_de_cliente": ids["numero_de_cliente"],
            "probabilidad": score,
            "enviar": enviar,
        })
        ruta = P.output / f"{variante}_{mes}.csv"
        with ruta.open("x", encoding="utf-8", newline="") as salida:
            recomendacion.to_csv(salida, index=False)
        segundos_salida = perf_counter() - inicio
        filas.append({
            "mes": mes, "variante": variante, "meses_train": " ".join(map(str, meses)),
            "segundos_preparacion": segundos_preparacion, "segundos_entrenar": segundos_entrenar,
            "segundos_scoring_y_csv": segundos_salida,
            "segundos_b": segundos_preparacion + segundos_entrenar + segundos_salida,
        })
    return filas


def medir(con, fila):
    mes, variante = fila["mes"], fila["variante"]
    ruta = P.output / f"{variante}_{mes}.csv"
    envios, aciertos = con.execute(
        """SELECT count(*), count_if(p1.cliente IS NOT NULL AND p2.cliente IS NULL)
           FROM read_csv(?) s
           LEFT JOIN presencia p1 ON p1.cliente=s.numero_de_cliente AND p1.mes=?
           LEFT JOIN presencia p2 ON p2.cliente=s.numero_de_cliente AND p2.mes=?
           WHERE s.enviar=1""",
        [str(ruta), sumar(mes, 1), sumar(mes, 2)],
    ).fetchone()
    return {**fila, "envios": envios, "baja2_contactadas": aciertos,
            "ganancia_fija": aciertos * G_BAJA2 + (envios - aciertos) * G_OTRO}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    P.crear()
    carpeta = RAIZ / "entrada_simulada"
    carpeta.mkdir()
    estrategia = Estrategia("B", CFG["estrategias"]["B"])
    carpeta_resultados = RAIZ / "simulacion_b.csv"
    with conectar() as con:
        exportar(con, args.dataset, carpeta)
        fraccion = get_meta(con, "fraccion_envios")
        if fraccion is None:
            raise ValueError("Falta la fracción de envíos en la base")
        filas = []
        for mes in MESES:
            filas.extend(predecir_mes(con, estrategia, mes, carpeta, fraccion))
        medidas = [medir(con, fila) for fila in filas]
    controles = {f["mes"]: f["ganancia_fija"] for f in medidas if f["variante"] == "control"}
    for fila in medidas:
        fila["delta_vs_control"] = fila["ganancia_fija"] - controles[fila["mes"]]
        print(f"{fila['mes']} {fila['variante']}: {fila['ganancia_fija']:.2f} M, "
              f"delta {fila['delta_vs_control']:+.2f} M", flush=True)
    with carpeta_resultados.open("x", encoding="utf-8", newline="") as archivo:
        writer = csv.DictWriter(archivo, fieldnames=list(medidas[0]))
        writer.writeheader()
        writer.writerows(medidas)


if __name__ == "__main__":
    main()
