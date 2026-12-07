#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname "$0")/../.."
repo=$PWD
root=$repo/data/recovery
base=$root/base
comparacion=$root/comparacion
out=$comparacion/resultados
python=$root/venv/bin/python
scripts=$repo/experimentos/missings
branch=missings_experimentos
fork=https://github.com/sgonzalezr96/dmeyf-pipeline-churn.git
dest=experimentos/missings/resultados
export NUM_THREADS=8 CHURN_MUESTRA=1 OPENBLAS_NUM_THREADS=1
export MISSINGS_RESULTADOS=$out GIT_TERMINAL_PROMPT=0
unset GH_TOKEN GITHUB_TOKEN GH_DEBUG
exec 9>"$root/continuacion.lock"
flock -n 9
mkdir -p "$out"
exec >>"$comparacion/ejecucion.log" 2>&1
git_https() { git -c credential.helper= -c 'credential.helper=!gh auth git-credential' "$@"; }
guardia_git() {
    test "$(git branch --show-current)" = "$branch"
    test "$(git remote get-url --push --all origin)" = "$fork"
    test -z "$(git status --porcelain)"
}
publicar() (
    flock -x 8
    guardia_git
    "$python" "$scripts/resumir.py" "$out"
    printf '\n## Estado de la corrida\n\n%s\n' "$2" >> "$out/RESULTADOS_MISSINGS.md"
    cp "$out/RESULTADOS_MISSINGS.md" RESULTADOS_MISSINGS.md
    mkdir -p "$dest"
    local files=(RESULTADOS_MISSINGS.md)
    local artifact
    for artifact in mediciones_control.csv mediciones_indicadores.csv mediciones_ridge.csv operacion_control.csv operacion_indicadores.csv operacion_ridge.csv walk_forward.csv estabilidad.csv; do
        if [[ -f "$out/$artifact" ]]; then
            sed 's/\r$//' "$out/$artifact" > "$dest/$artifact"
            files+=("$dest/$artifact")
        fi
    done
    git add -- "${files[@]}"
    git diff --cached --check
    if ! git diff --cached --quiet; then
        git -c user.name=Codex -c user.email=codex@users.noreply.github.com commit -m "$1" -- "${files[@]}"
    fi
    # A transient publish failure does not discard local commits or repeat training.
    local attempt
    for attempt in 1 2 3; do
        if git_https push origin "HEAD:refs/heads/$branch"; then
            return
        fi
        sleep 15
    done
    printf 'Publicación pendiente para %s\n' "$(git rev-parse --short HEAD)" >&2
    return 1
) 8>"$root/publicacion.lock"
# El control se retoma desde el primer mes sin medición confirmada.
guardia_git
"$python" "$scripts/medir.py" "$base" --continuar
cp "$base/mediciones.csv" "$out/mediciones_control.csv"
"$python" "$scripts/exportar_base.py" "$base" "$out/operacion_control.csv"
publicar 'Publicar mediciones operativas del control de faltantes' 'Control A completo. Pendientes la comparación de 2019 y la operación de indicadores y Ridge.'
if ! CHURN_HOME="$base" "$python" "$scripts/walk_forward.py" >"$comparacion/walk_forward.log" 2>&1; then
    publicar 'Registrar comparación de faltantes incompleta' 'Control A completo. La comparación de 2019 falló. Se conservan las evaluaciones agregadas que llegaron a completarse. Quedan pendientes las mediciones de indicadores y Ridge.'
    exit 1
fi
publicar 'Publicar comparación de faltantes con el protocolo de 2019' 'Control A y comparación de 2019 completos. Pendientes las mediciones operativas de indicadores y Ridge.'
printf '%s\n' 'Indicadores y Ridge siguen pendientes: sus corridas operativas requieren modelos iniciales propios.'
