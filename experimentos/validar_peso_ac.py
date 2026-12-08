"""Valida BAJA+3 con peso 0,5 en las estrategias congeladas A y C."""
import argparse
import csv
from pathlib import Path

import duckdb

from churn.config import CFG, P, rango
from churn.db import get_meta
from churn.estrategias import Estrategia
from targets_estrategias import datos_entrenamiento, evaluar, meses_entrenamiento
from validar_pesos_b import ajustar, preparar_evaluacion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()

    with duckdb.connect(str(P.db), read_only=True) as con:
        preparar_evaluacion(con, args.dataset)
        fraccion = get_meta(con, "fraccion_envios")
        if fraccion is None:
            raise ValueError("Falta la fracción de envíos")
        with args.salida.open("x", encoding="utf-8", newline="") as archivo:
            writer = None
            for nombre in ("A", "C"):
                estrategia = Estrategia(nombre, CFG["estrategias"][nombre])
                meses = meses_entrenamiento(estrategia, 202001)
                datos = datos_entrenamiento(con, estrategia.tipo, meses)
                paquete = ajustar(estrategia, datos, {"baja3_peso_05": 0.5})
                del datos
                for mes in rango(202001, 202006):
                    fila, = evaluar(con, estrategia, mes, meses, paquete, fraccion)
                    fila["peso_baja3"] = 0.5
                    if writer is None:
                        writer = csv.DictWriter(archivo, fieldnames=list(fila))
                        writer.writeheader()
                    writer.writerow(fila)
                    archivo.flush()
                del paquete


if __name__ == "__main__":
    main()
