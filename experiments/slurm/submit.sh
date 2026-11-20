#!/bin/bash
# Submit one Python module of this repository as a SLURM job.
#
#   experiments/slurm/submit.sh <job-name> <module> [module arguments...]
#
# Prints the sbatch command; with SUBMIT=1 it submits it and prints the job id.
# Partition, account, log directory and interpreter come from data_paths.py.
# Resources come from the environment:
#   KIND   cpu | gpu (default cpu). gpu adds --gres=gpu:1.
#   QOS    default data_paths.SLURM_QOS[KIND]
#   CPUS   default 8
#   MEM    default 16G
#   TIME   default 04:00:00
#   AFTER  a dependency, e.g. afterok:<job id>
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

[ $# -ge 2 ] || { echo "usage: $0 <job-name> <module> [args...]" >&2; exit 2; }
NAME="$1"; MODULE="$2"; shift 2

PY="$("${PYTHON:-python3}" -c 'from src.paths import P; print(P.PYTHON)')"
setting() { "$PY" -c "from src.paths import P; print($1)"; }

KIND="${KIND:-cpu}"
QOS="${QOS:-$(setting "P.SLURM_QOS['$KIND']")}"
PARTITION="$(setting P.SLURM_PARTITION)"
ACCOUNT="$(setting P.SLURM_ACCOUNT)"
LOG_DIR="$(setting P.SLURM_LOG_DIR)"
mkdir -p "$LOG_DIR"

ARGS=(--parsable --job-name="$NAME" --nodes=1 --partition="$PARTITION" --qos="$QOS"
      --cpus-per-task="${CPUS:-8}" --mem="${MEM:-16G}" --time="${TIME:-04:00:00}"
      --output="$LOG_DIR/%x_%j.out")
[ "$KIND" = gpu ] && ARGS+=(--gres=gpu:1)
[ -n "$ACCOUNT" ] && ARGS+=(--account="$ACCOUNT")
[ -n "${AFTER:-}" ] && ARGS+=(--dependency="$AFTER")

CMD="cd $(printf %q "$REPO") && exec $(printf %q "$PY") -m $MODULE$(printf ' %q' "$@")"

if [ "${SUBMIT:-0}" = 1 ]; then
    sbatch "${ARGS[@]}" --wrap "$CMD"
else
    echo "sbatch$(printf ' %q' "${ARGS[@]}") --wrap $(printf %q "$CMD")" >&2
    echo "<job id of $NAME>"
fi
