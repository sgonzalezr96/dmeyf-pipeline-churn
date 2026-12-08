"""Compara pesos de BAJA+3 en 2019 sin ajustar los de BAJA+1 y BAJA+2.

Usar un CHURN_HOME de laboratorio con el histórico, las variables rank y
la base preparados. El control y las variantes usan las mismas filas por
semilla, el mismo corte y un rezago de tres meses.

    uv run --with optuna python experimentos/targets_con_pesos.py --salida pesos_baja3.csv
"""
import argparse
import csv
from pathlib import Path

from churn.config import CFG, rango
from churn.estrategias import Estrategia
from churn.lab import Datos
from targets import B3, BASE, TRES_BAJAS, Mes

VARIANTES = (
    ("sin_baja3", BASE, {}),
    ("baja3_peso_025", TRES_BAJAS, {B3: 0.25}),
    ("baja3_peso_05", TRES_BAJAS, {B3: 0.5}),
    ("baja3_peso_1", TRES_BAJAS, {B3: 1.0}),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--semillas", type=int, default=1)
    args = parser.parse_args()
    cfg = Estrategia("B", CFG["estrategias"]["B"]).cfg_entrenamiento()
    if not 1 <= args.semillas <= len(cfg["semillas"]):
        parser.error(f"--semillas debe estar entre 1 y {len(cfg['semillas'])}")
    cfg["semillas"] = cfg["semillas"][:args.semillas]

    datos = Datos()
    datos.usar_tipo("rank")
    totales = dict.fromkeys((nombre for nombre, _, _ in VARIANTES), 0.0)
    with args.salida.open("x", encoding="utf-8", newline="") as archivo:
        writer = None
        for mes in rango(201906, 201910):
            fold = Mes(datos, mes)
            filas = [fold.evaluar(nombre, positivos, pesos, cfg) for nombre, positivos, pesos in VARIANTES]
            control = filas[0]["ganancia_fija"]
            for fila in filas:
                fila["delta_vs_control"] = fila["ganancia_fija"] - control
                totales[fila["variante"]] += fila["ganancia_fija"]
            if writer is None:
                writer = csv.DictWriter(archivo, fieldnames=list(filas[0]))
                writer.writeheader()
            writer.writerows(filas)
            archivo.flush()
            del fold

    for nombre, total in sorted(totales.items(), key=lambda par: -par[1]):
        print(f"{nombre}: {total:.2f} M | diferencia: {total - totales['sin_baja3']:+.2f} M")


if __name__ == "__main__":
    main()
