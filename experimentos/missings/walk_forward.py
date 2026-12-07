"""Compara las transformaciones sobre crudo y rank con el protocolo de 2019."""

import csv
import hashlib
import os
from pathlib import Path
import time

import duckdb
import lightgbm as lgb
import numpy as np

from churn import datos, faltantes, ganancia
from churn.config import CFG, NUM_THREADS, P, rango, sumar
from churn.db import get_meta
from churn.estrategias import PARAMS_FIJOS

SEMILLAS = (101737, 303011, 602909, 707717, 906007)
CAMPOS = ("tipo", "variante", "mes", "semilla", "filas_train", "hash_filas",
          "ganancia_fija", "ganancia_optima", "auc", "segundos")


def evaluar(tipo, variante, mes, semilla, filas, huella, probabilidades, clase, corte, segundos):
    curva = ganancia.curva(clase == "BAJA+2", probabilidades)
    return dict(tipo=tipo, variante=variante, mes=mes, semilla=semilla, filas_train=filas,
                hash_filas=huella, ganancia_fija=float(curva[corte - 1]),
                ganancia_optima=float(curva.max()),
                auc=ganancia.auc(np.isin(clase, ["BAJA+1", "BAJA+2"]), probabilidades),
                segundos=segundos)


def guardar(ruta, filas):
    temporal = ruta.with_suffix(".tmp")
    with temporal.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=CAMPOS)
        escritor.writeheader()
        escritor.writerows(filas)
    temporal.replace(ruta)


def correr():
    salida = Path(os.environ["MISSINGS_RESULTADOS"])
    salida.mkdir(parents=True, exist_ok=True)
    ruta = salida / "walk_forward.csv"
    acumuladas = []
    if ruta.exists():
        with ruta.open(newline="", encoding="utf-8") as archivo:
            acumuladas = list(csv.DictReader(archivo))
    completas = {(r["tipo"], r["variante"], int(r["mes"])) for r in acumuladas if r["semilla"] == "ensamble"}

    with duckdb.connect(str(P.db), read_only=True) as con:
        clases = con.execute("SELECT numero_de_cliente, mes, clase_ternaria FROM clase "
                             "WHERE mes BETWEEN 201903 AND 201910").df()
        corte = float(get_meta(con, "fraccion_envios"))
    clases = {int(m): g.set_index("numero_de_cliente").clase_ternaria for m, g in clases.groupby("mes")}
    base = {**PARAMS_FIJOS, **CFG["modelo"]["hiperparametros"], "num_threads": NUM_THREADS}
    base["num_leaves"] = int(base["num_leaves"])

    for tipo in ("crudo", "rank"):
        cache = {}
        for mes in rango(201903, 201910):
            ids, X, features = datos.cargar_variables(tipo, [mes])
            c = clases[mes].reindex(ids.numero_de_cliente).to_numpy()
            if any(valor not in ("CONTINUA", "BAJA+1", "BAJA+2") for valor in c):
                raise ValueError(f"Clases ausentes o inválidas en {mes}")
            mascara = [(c != "CONTINUA") | (np.random.default_rng([s, mes]).random(len(c)) < .05)
                       for s in SEMILLAS]
            keep = np.any(mascara, axis=0)
            if mes <= 201908:
                cache[mes] = (X[keep], c[keep], np.asarray(mascara)[:, keep])
            if mes < 201906:
                continue
            partes = [cache[m] for m in rango(201903, sumar(mes, -2))]
            for variante in faltantes.VARIANTES:
                if (tipo, variante, mes) in completas:
                    continue
                resultados, predicciones = [], []
                inicio = time.perf_counter()
                for k, semilla in enumerate(SEMILLAS):
                    t = time.perf_counter()
                    tr = np.concatenate([matriz[mascaras[k]] for matriz, _, mascaras in partes])
                    clase = np.concatenate([etiquetas[mascaras[k]] for _, etiquetas, mascaras in partes])
                    huella = hashlib.sha256()
                    for matriz, _, mascaras in partes:
                        huella.update(np.packbits(mascaras[k]).tobytes())
                    estado = faltantes.ajustar(tr, features, variante)
                    tr, nombres = faltantes.transformar(tr, features, estado)
                    prueba, _ = faltantes.transformar(X, features, estado)
                    parametros = {**base, "seed": semilla, "bagging_seed": semilla,
                                  "feature_fraction_seed": semilla}
                    parametros["min_data_in_leaf"] = max(20, round(
                        base["min_data_in_leaf"] * len(tr) / CFG["modelo"]["filas_baseline"]))
                    ds = lgb.Dataset(tr, label=np.isin(clase, ["BAJA+1", "BAJA+2"]),
                                     feature_name=nombres, params={"max_bin": 31, "verbose": -1})
                    modelo = lgb.train(parametros, ds, num_boost_round=CFG["modelo"]["iteraciones"])
                    p = modelo.predict(prueba, num_threads=NUM_THREADS)
                    predicciones.append(p)
                    resultados.append(evaluar(tipo, variante, mes, semilla, len(tr), huella.hexdigest(), p,
                                               c, round(corte * len(c)), time.perf_counter() - t))
                    print(f"{tipo} {variante} {mes} semilla {semilla} completada", flush=True)
                    del tr, prueba, ds, modelo
                resultados.append(evaluar(tipo, variante, mes, "ensamble", "", "",
                                           np.mean(predicciones, axis=0), c, round(corte * len(c)),
                                           time.perf_counter() - inicio))
                acumuladas.extend(resultados)
                guardar(ruta, acumuladas)
                print(f"{tipo} {variante} {mes} guardado", flush=True)


if __name__ == "__main__":
    correr()
