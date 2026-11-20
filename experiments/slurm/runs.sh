# Sourced by experiments/05..09: helpers that submit pipeline runs through submit.sh.
#   experiments/0X_name.sh            print the sbatch commands
#   experiments/0X_name.sh --submit   submit them
# A run's resources come from the environment: KIND (default gpu: on clusters that
# cap CPU-only jobs, a GPU job is the way to many CPUs; the GPU itself is unused),
# CPUS (default 15), MEM (default 64G), TIME (default 02:00:00), QOS (default
# data_paths.SLURM_QOS[KIND]). A run resumes from its fold cache, so a run longer
# than one job's time limit is submitted as JOBS (default 1) jobs chained one
# after another, each continuing where the previous one stopped.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SUBMIT_SH="$REPO/experiments/slurm/submit.sh"
export SUBMIT=0
[ "${1:-}" = --submit ] && export SUBMIT=1
cd "$REPO"
PY="$("${PYTHON:-python3}" -c 'from src.paths import P; print(P.PYTHON)')"

# tasks <labels attribute expression>: task keys, space separated.
tasks() { "$PY" -c "from src import labels; print(' '.join(k for _, k in labels.$1))"; }

# extract <cohort>: GPU job filling the embedding cache (quick when it is full). Prints its job id.
extract() {
    KIND=gpu CPUS=8 MEM=64G TIME=02:00:00 "$SUBMIT_SH" "embed_$1" src.model.embeddings --cohort "$1"
}

# run <run name> [after job id] -- <pipeline arguments>: one pipeline run. Prints its last job id.
run() {
    local name="$1" after=""; shift
    if [ "$1" != -- ]; then after="$1"; shift; fi
    shift
    local cpus="${CPUS:-15}" dep="" job i
    [ -n "$after" ] && dep="afterok:$after"
    for ((i = 1; i <= ${JOBS:-1}; i++)); do
        job=$(AFTER="$dep" CPUS="$cpus" MEM="${MEM:-64G}" TIME="${TIME:-02:00:00}" KIND="${KIND:-gpu}" \
            "$SUBMIT_SH" "$name" src.model.pipeline --run "$name" --workers "$cpus" "$@")
        dep="afterany:$job"
    done
    echo "$job"
}
