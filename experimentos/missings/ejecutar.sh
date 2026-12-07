#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/../.." && pwd)
base=$(realpath "$1")
trabajo=$(realpath "$2")
python="$repo/.venv/bin/python"
scripts="$repo/experimentos/missings"
export NUM_THREADS=8 CHURN_MUESTRA=1 OPENBLAS_NUM_THREADS=1
export MISSINGS_RESULTADOS="$trabajo/resultados"
mkdir -p "$MISSINGS_RESULTADOS"

# Evitar interferencia entre la medición base y los entrenamientos del experimento.
while tmux has-session -t '=churn-missings-base' 2>/dev/null; do
    sleep 30
done
if ! grep -q '^202006,.*,[[:space:]]*0[[:space:]]*$' "$base/mediciones.csv"; then
    printf 'La corrida base quedó incompleta. Revisar %s/ejecucion.log\n' "$base" >&2
    exit 1
fi
"$python" "$scripts/exportar_base.py" "$base" "$MISSINGS_RESULTADOS/operacion_control.csv"
"$python" "$scripts/resumir.py" "$MISSINGS_RESULTADOS"
CHURN_HOME="$base" "$python" "$scripts/walk_forward.py" 2>&1 | tee "$trabajo/walk_forward.log"
"$python" "$scripts/resumir.py" "$MISSINGS_RESULTADOS"

for variante in indicadores ridge; do
    corrida="$trabajo/$variante"
    mkdir "$corrida"
    sed "/^modelo:/a\  faltantes: $variante" "$base/config.yaml" > "$corrida/config.yaml"
    estado=0
    "$python" "$scripts/medir.py" "$corrida" > "$corrida/ejecucion.log" 2>&1 || estado=$?
    if grep -Eq '^20200[1-6],.*,[[:space:]]*0[[:space:]]*$' "$corrida/mediciones.csv"; then
        "$python" "$scripts/exportar_base.py" "$corrida" "$MISSINGS_RESULTADOS/operacion_$variante.csv"
    fi
    "$python" "$scripts/resumir.py" "$MISSINGS_RESULTADOS"
    if (( estado )); then
        printf '%s falló con código %s. Revisar %s/ejecucion.log\n' "$variante" "$estado" "$corrida" >&2
    fi
done
