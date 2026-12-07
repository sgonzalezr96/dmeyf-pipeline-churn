"""Compara targets con rezago de tres meses en un CHURN_HOME de laboratorio.

Desde la raíz del repo, apuntar CHURN_HOME a un bootstrap o snapshot de prueba
con histórico y variables rank de 2019. El experimento abre el estado existente
en modo lectura y escribe solo el CSV indicado.

    uv run --with optuna python experimentos/targets.py --trials 8 --semillas 1 --salida targets_piloto.csv

Para la corrida final, usar todos los clientes, aumentar a 3 semillas y ajustar
el presupuesto con los tiempos observados. --trials se aplica a cada búsqueda.
"""
import argparse
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import optuna
import pandas as pd

from churn.config import CFG, NUM_THREADS, rango, sumar
from churn.datos import archivo_historia
from churn.estrategias import construir_dataset, entrenar_modelos
from churn.lab import Datos, ganancia_en, log
from churn.ganancia import curva

AJUSTE = (201906, 201907)
EVALUACION = (201909, 201910)
SEMILLAS = (101737, 303011, 602909, 707717, 906007)
B1, B2, B3 = "BAJA+1", "BAJA+2", "BAJA+3"
BASE = (B1, B2)
TRES_BAJAS = (B1, B2, B3)


def clase_tres_meses(mes, clientes, clase_ternaria):
    """Conserva las primeras dos bajas y detecta la ausencia en el tercer mes."""
    futuro = archivo_historia(sumar(mes, 3))
    if not futuro.is_file():
        raise FileNotFoundError(f"Falta la foto del tercer mes para {mes}: {futuro}")
    with duckdb.connect() as con:
        presentes = con.execute(
            "SELECT DISTINCT CAST(numero_de_cliente AS BIGINT) AS cliente FROM read_parquet(?)",
            [str(futuro)],
        ).fetchnumpy()["cliente"]
    clase = clase_ternaria.copy()
    clase[(clase == "CONTINUA") & ~np.isin(clientes, presentes)] = B3
    return clase


class Mes:
    def __init__(self, datos, mes):
        self.mes = mes
        self.meses_train = rango(201903, sumar(mes, -3))
        partes = [datos.matriz(m) for m in self.meses_train]
        X = np.concatenate([p[1] for p in partes]) if len(partes) > 1 else partes[0][1]
        self.clase = np.concatenate([
            clase_tres_meses(m, clientes, clase)
            for m, (clientes, _, _, clase) in zip(self.meses_train, partes)
        ])
        self.dataset = construir_dataset(
            X, np.isin(self.clase, BASE), partes[0][2], free_raw_data=True,
        )
        _, self.X_eval, features, clase_eval = datos.matriz(mes)
        if any(p[2] != features for p in partes):
            raise ValueError(f"Las variables de entrenamiento y evaluación difieren para {mes}")
        self.baja2 = clase_eval == B2
        self.envios = round(datos.fraccion_fija * len(clase_eval))
        datos.matrices.clear()

    def evaluar(self, nombre, positivos, pesos, cfg):
        tiempo = perf_counter()
        pesos_fila = np.ones(len(self.clase), dtype=np.float32)
        for clase, peso in pesos.items():
            pesos_fila[self.clase == clase] = peso
        self.dataset.set_weight(pesos_fila)
        modelos, _, filas = entrenar_modelos(
            None, np.isin(self.clase, positivos), self.clase, cfg, dtrain=self.dataset,
        )
        score = np.mean([
            modelo.predict(self.X_eval, num_threads=NUM_THREADS)
            for modelo in modelos.values()
        ], axis=0)
        resultado = {
            "variante": nombre,
            "mes": self.mes,
            "meses_train": " ".join(map(str, self.meses_train)),
            "envios": self.envios,
            "baja2": int(self.baja2.sum()),
            "ganancia_fija": ganancia_en(curva(self.baja2, score), self.envios),
            "filas_train_media": np.mean([r["filas"] for r in filas.values()]),
            "peso_b1": pesos.get(B1, 1.0),
            "peso_b2": pesos.get(B2, 1.0),
            "peso_b3": pesos.get(B3, 1.0),
            "semillas": " ".join(map(str, cfg["semillas"])),
            "segundos": perf_counter() - tiempo,
        }
        log(f"{nombre} {self.mes}: ganancia {resultado['ganancia_fija']:.2f} M, "
            f"{resultado['segundos']:.0f} s")
        return resultado


def buscar(nombre, ajuste, positivos, clases_a_ajustar, cfg, trials):
    estudio = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=101737, n_startup_trials=3))
    estudio.enqueue_trial({clase: 1.0 for clase in clases_a_ajustar})

    def objetivo(trial):
        pesos = {clase: trial.suggest_float(clase, 0.25, 4.0, log=True) for clase in clases_a_ajustar}
        return float(np.mean([mes.evaluar(nombre, positivos, pesos, cfg)["ganancia_fija"] for mes in ajuste]))

    estudio.optimize(objetivo, n_trials=trials)
    log(f"{nombre}: pesos elegidos {estudio.best_params}")
    return estudio.best_params


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--semillas", type=int, choices=range(1, len(SEMILLAS) + 1), default=1)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    if args.trials < 2:
        parser.error("--trials debe ser al menos 2 para comparar pesos con el control de peso 1")
    if args.salida.exists():
        parser.error(f"El archivo ya existe: {args.salida}")

    cfg = {
        "semillas": SEMILLAS[:args.semillas],
        "hiperparametros": CFG["modelo"]["hiperparametros"],
        "iteraciones": CFG["modelo"]["iteraciones"],
        "escalar_min_data": True,
        # Mismas filas en cada variante: también se conservan las BAJA+3
        # cuando el target de control las trata como negativas.
        "fraccion_continua": 0.05,
    }
    datos = Datos()
    datos.usar_tipo("rank")
    ajuste = [Mes(datos, mes) for mes in AJUSTE]
    pesos_12 = buscar("optuna_b1_b2", ajuste, BASE, (B1, B2), cfg, args.trials)
    pesos_13 = buscar("optuna_b1_b3", ajuste, TRES_BAJAS, (B1, B3), cfg, args.trials)
    del ajuste
    variantes = (
        ("control_b1_b2", BASE, {}),
        ("tres_bajas_peso_igual", TRES_BAJAS, {}),
        ("optuna_b1_b2", BASE, pesos_12),
        ("optuna_b1_b3", TRES_BAJAS, pesos_13),
    )
    resultados = []
    for mes in EVALUACION:
        fold = Mes(datos, mes)
        resultados.extend(fold.evaluar(nombre, positivos, pesos, cfg) for nombre, positivos, pesos in variantes)
        del fold
    tabla = pd.DataFrame(resultados)
    control = tabla.loc[tabla["variante"] == "control_b1_b2"].set_index("mes")["ganancia_fija"]
    tabla["delta_vs_control"] = tabla["ganancia_fija"] - tabla["mes"].map(control)
    with args.salida.open("x", encoding="utf8", newline="") as archivo:
        tabla.to_csv(archivo, index=False)
    print(tabla.pivot(index="mes", columns="variante", values="delta_vs_control").to_string())


if __name__ == "__main__":
    main()
