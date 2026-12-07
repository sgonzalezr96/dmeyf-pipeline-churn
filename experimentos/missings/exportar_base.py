"""Exporta métricas agregadas de una corrida base terminada, sin datos individuales."""
import argparse
import csv
from pathlib import Path

import duckdb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corrida", type=Path)
    parser.add_argument("salida", type=Path)
    args = parser.parse_args()
    with (args.corrida / "mediciones.csv").open(newline="", encoding="utf-8") as archivo:
        mediciones = list(csv.DictReader(archivo))

    completadas = {int(fila["etapa"]): fila for fila in mediciones
                   if fila["etapa"].isdigit() and fila["codigo"] == "0"}
    if not completadas:
        parser.error("La corrida todavía no tiene meses operativos completados.")

    with duckdb.connect(str(args.corrida / "data/pipeline.duckdb"), read_only=True) as con:
        resultado = con.execute("""
            SELECT r.mes, r.segundos AS segundos_registro, d.campeona, e.estrategia,
                   m.envios, m.ganancia, m.ganancia_optima, m.auc
            FROM registro r
            JOIN decisiones d USING (mes)
            CROSS JOIN (VALUES ('A'), ('B'), ('C')) AS e(estrategia)
            LEFT JOIN metricas m ON m.mes = r.mes AND m.estrategia = e.estrategia
            WHERE r.estado = 'ok' AND r.mes IN (SELECT unnest(?))
            ORDER BY r.mes, e.estrategia
        """, [list(completadas)])
        columnas = [campo[0] for campo in resultado.description]
        filas = resultado.fetchall()

    if len(filas) != 3 * len(completadas):
        parser.error("Los meses completados del registro no coinciden con las mediciones.")
    temporal = args.salida.with_suffix(".tmp")
    with temporal.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow([*columnas, "segundos_pared", "pico_rss_kib", "cumple_15_min"])
        for fila in filas:
            medicion = completadas[fila[0]]
            segundos = float(medicion["segundos"])
            escritor.writerow([*fila, segundos, int(medicion["pico_rss_kib"]), segundos <= 900])
    temporal.replace(args.salida)


if __name__ == "__main__":
    main()
