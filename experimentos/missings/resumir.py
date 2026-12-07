"""Genera resultados agregados del walk-forward y de la simulación de 2020."""
import html
from pathlib import Path
import sys

import pandas as pd


def tabla(df):
    if df.empty:
        return "Sin pruebas completas."
    columnas = list(df.columns)
    alineacion = ["---"] * len(columnas)
    filas = [[str(v) if pd.notna(v) else "—" for v in fila]
             for fila in df.itertuples(index=False, name=None)]
    return "\n".join("| " + " | ".join(fila) + " | " for fila in [columnas, alineacion, *filas])


def resumir(wf):
    if wf.empty:
        return pd.DataFrame()
    claves = ["tipo", "mes", "semilla"]
    base = wf[wf.variante == "control"][claves + ["ganancia_fija", "hash_filas"]]
    pareadas = wf[wf.variante != "control"].merge(base, on=claves, suffixes=("", "_control"))
    semillas = pareadas.semilla != "ensamble"
    if not (pareadas.loc[semillas, "hash_filas"] == pareadas.loc[semillas, "hash_filas_control"]).all():
        raise ValueError("La muestra de entrenamiento difiere entre variantes")
    pareadas["delta"] = pareadas.ganancia_fija - pareadas.ganancia_fija_control
    filas = []
    for (tipo, variante), grupo in pareadas.groupby(["tipo", "variante"]):
        ensamble = grupo[grupo.semilla == "ensamble"]
        sueltas = grupo[grupo.semilla != "ensamble"]
        ruido = (sueltas.delta - sueltas.groupby("mes").delta.transform("mean")).std()
        media = ensamble.delta.mean()
        ganados = int((ensamble.delta > 0).sum())
        completa = len(ensamble) == 5 and len(sueltas) == 25
        filas.append(dict(variables=tipo, variante=variante, meses=len(ensamble), ganados=ganados,
                          delta_millones=round(media, 3), ruido_semillas=round(ruido, 3),
                          cumple_criterio=(ganados >= 4 and media > ruido) if completa else "Pendiente"))
    return pd.DataFrame(filas)


def main():
    carpeta = Path(sys.argv[1])
    wf_path = carpeta / "walk_forward.csv"
    wf = pd.read_csv(wf_path) if wf_path.exists() else pd.DataFrame()
    resumen = resumir(wf)
    piezas = []
    for variante in ("control", "indicadores", "ridge"):
        ruta = carpeta / f"operacion_{variante}.csv"
        if ruta.exists():
            datos = pd.read_csv(ruta).assign(variante=variante)
            piezas.append(datos)
    operacion = pd.concat(piezas, ignore_index=True) if piezas else pd.DataFrame()
    tiempos = (operacion[["variante", "mes", "segundos_pared", "pico_rss_kib", "cumple_15_min"]]
               .drop_duplicates().round(2) if not operacion.empty else operacion)
    if not resumen.empty:
        resumen.to_csv(carpeta / "estabilidad.csv", index=False)
    texto = (
        "# Resultados de faltantes\n\n"
        "## Selección con 2019\n\n"
        "Ganancia fija en millones. El criterio exige ganar al menos cuatro meses y superar "
        "el desvío de los deltas pareados por semilla, centrados por mes.\n\n"
        f"{tabla(resumen)}\n\n"
        "## Operación de 2020\n\n"
        "A, B y C del pipeline corren juntos. Los segundos de pared incluyen el reporte y se "
        "comparan con 900 segundos. El pico RSS se mide por proceso del pipeline.\n\n"
        f"{tabla(tiempos)}\n"
    )
    (carpeta / "RESULTADOS_MISSINGS.md").write_text(texto, encoding="utf-8")
    secciones = [("Estabilidad y ganancia fija en 2019", resumen),
                 ("Tiempo y memoria en 2020", tiempos),
                 ("Ganancia operativa por modelo", operacion)]
    bloques = "".join(f"<h2>{html.escape(titulo)}</h2>" +
                      (df.to_html(index=False, na_rep="—", border=0) if not df.empty
                       else "<p>Sin pruebas completas.</p>") for titulo, df in secciones)
    (carpeta / "dashboard_missings.html").write_text(
        '<!doctype html><html lang="es"><meta charset="utf-8"><title>Experimento de faltantes</title>'
        '<style>body{font:16px system-ui;margin:2rem;color:#182b36;background:#f5f8fa}'
        'table{border-collapse:collapse;background:white}td,th{padding:.5rem;text-align:right;'
        'border-bottom:1px solid #dbe4ea}th{background:#dcebf2}h2{margin-top:2rem}</style>'
        '<h1>Experimento de faltantes</h1>' + bloques + '</html>', encoding="utf-8")


if __name__ == "__main__":
    main()
