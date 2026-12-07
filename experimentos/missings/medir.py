import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("corrida", type=Path)
parser.add_argument("--continuar", action="store_true")
args = parser.parse_args()
root = args.corrida.resolve()
churn = Path(sys.executable).with_name("churn")
env = dict(os.environ, CHURN_HOME=str(root), CHURN_MUESTRA="1", NUM_THREADS="8")
stages = [("bootstrap", ["bootstrap"]), ("exportar", ["exportar", "202001", "202006"])]
stages += [(str(month), ["simular", str(month), str(month)]) for month in range(202001, 202007)]
mediciones = root / "mediciones.csv"
campos = ["etapa", "segundos", "pico_rss_kib", "codigo"]
if args.continuar:
    import duckdb

    with mediciones.open(newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        realizadas = list(reader)
        if reader.fieldnames != campos:
            sys.exit("Encabezado de mediciones inesperado.")
    completadas = [fila["etapa"] for fila in realizadas]
    if (len(completadas) < 2
            or completadas != [etapa for etapa, _ in stages[:len(completadas)]]
            or any(fila["codigo"] != "0" for fila in realizadas)
            or not mediciones.read_bytes().endswith(b"\n")):
        sys.exit("Las mediciones no forman un prefijo completo y exitoso.")
    with duckdb.connect(str(root / "data/pipeline.duckdb"), read_only=True) as con:
        registro = con.execute(
            "SELECT mes, estado FROM registro WHERE mes >= 202001 ORDER BY mes"
        ).fetchall()
    if registro != [(int(mes), "ok") for mes in completadas[2:]]:
        sys.exit("El registro operativo y las mediciones difieren.")
    stages = stages[len(completadas):]
    for mes, _ in stages:
        if not (root / f"data/meses_prueba/{mes}.csv").stat().st_size:
            sys.exit(f"Falta la exportación de {mes}.")
        for artefacto in (f"{mes}.log", f"input/{mes}.csv", f"output/churn_{mes}.csv",
                          f"data/historia/{mes}.parquet", f"data/variables/crudo/{mes}.parquet",
                          f"data/variables/rank/{mes}.parquet"):
            if (root / artefacto).exists():
                sys.exit(f"Hay un artefacto previo de {mes}: {artefacto}")
with mediciones.open("a" if args.continuar else "w", newline="") as csv_file:
    writer = csv.writer(csv_file, lineterminator="\n")
    if not args.continuar:
        writer.writerow(campos)
    csv_file.flush()
    for stage, args in stages:
        print(f"{stage}: iniciada", flush=True)
        started = time.monotonic()
        with (root / f"{stage}.log").open("w") as log:
            child = subprocess.Popen([str(churn), *args], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = code = os.waitstatus_to_exitcode(status)
        elapsed = time.monotonic() - started
        if args.continuar and code == 0:
            with duckdb.connect(str(root / "data/pipeline.duckdb"), read_only=True) as con:
                if con.execute("SELECT estado FROM registro WHERE mes = ?", [int(stage)]).fetchall() != [("ok",)]:
                    sys.exit(f"{stage} no quedó confirmado en el registro.")
        writer.writerow([stage, round(elapsed, 3), usage.ru_maxrss, code])
        csv_file.flush()
        os.fsync(csv_file.fileno())
        print(f"{stage}: {elapsed:.1f}s, {usage.ru_maxrss} KiB, código {code}", flush=True)
        if code:
            sys.exit(1)
