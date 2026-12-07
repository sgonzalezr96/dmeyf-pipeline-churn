import csv
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(sys.argv[1]).resolve()
churn = Path(sys.executable).with_name("churn")
env = dict(os.environ, CHURN_HOME=str(root), CHURN_MUESTRA="1", NUM_THREADS="8")
stages = [("bootstrap", ["bootstrap"]), ("exportar", ["exportar", "202001", "202006"])]
stages += [(str(month), ["simular", str(month), str(month)]) for month in range(202001, 202007)]
with (root / "mediciones.csv").open("w", newline="") as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(["etapa", "segundos", "pico_rss_kib", "codigo"])
    csv_file.flush()
    for stage, args in stages:
        print(f"{stage}: iniciada", flush=True)
        started = time.monotonic()
        with (root / f"{stage}.log").open("w") as log:
            child = subprocess.Popen([str(churn), *args], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = code = os.waitstatus_to_exitcode(status)
        elapsed = time.monotonic() - started
        writer.writerow([stage, round(elapsed, 3), usage.ru_maxrss, code])
        csv_file.flush()
        os.fsync(csv_file.fileno())
        print(f"{stage}: {elapsed:.1f}s, {usage.ru_maxrss} KiB, código {code}", flush=True)
        if code:
            sys.exit(1)
