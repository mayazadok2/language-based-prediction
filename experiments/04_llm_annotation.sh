#!/bin/bash
# Experiment 04: annotate the transcripts with the yes/no prompts (Qwen3.5-9B, GPU).
#
# Feeds Table 5, Supplementary Tables 11-12 and Supplementary Figure 3 directly,
# and, through the top-down features (src/features/top_down.py), every top-down result:
# Tables 2-4, Figures 1-2, Supplementary Tables 3-10 and 13-16 and
# Supplementary Figure 1.
#
# Submits four GPU jobs through experiments/slurm/annotate.sh:
#   IRAP: the 11 yes/no prompts, and the 23 CIU prompts (summed into correct_ciu);
#   WRAP: the 11 yes/no prompts, and the 23 CIU prompts on the hand-annotated subset
#         only (WRAP's correct_ciu comes from the transcribers' CIU codes).
# Outputs go to data_paths.ANNOTATIONS_DIR/<cohort>/ (the subset to wrap_ciu_subset/).
#
# Every answer is saved as it is generated, so a job that hits its time limit
# resumes where it stopped when this script is run again. The full WRAP yes/no
# pass takes most of a day on one GPU: set QOS and TIME for a long GPU queue,
# or resubmit until it completes.
#
#   experiments/04_llm_annotation.sh                 # submit
#   QOS=<qos> TIME=24:00:00 experiments/04_llm_annotation.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=$(python3 -c 'import data_paths; print(data_paths.PYTHON)')
get() { "$PY" -c "from src.paths import P; print($1)"; }

PARTITION=$(get P.SLURM_PARTITION)
ACCOUNT=$(get P.SLURM_ACCOUNT)
QOS=${QOS:-$(get 'P.SLURM_QOS["gpu"]')}
TIME=${TIME:-02:00:00}
LOGS=$(get P.SLURM_LOG_DIR)
WRAP_KEYS=$(get P.WRAP_CIU_SUBSET_KEYS)
mkdir -p "$LOGS"

submit() {
    sbatch --partition="$PARTITION" --qos="$QOS" --time="$TIME" \
        ${ACCOUNT:+--account="$ACCOUNT"} \
        --output="$LOGS/%x_%j.out" --error="$LOGS/%x_%j.err" \
        experiments/slurm/annotate.sh "$@"
}

submit --cohort irap --variable_set yes_no
submit --cohort irap --variable_set ciu
submit --cohort wrap --variable_set yes_no
submit --cohort wrap --variable_set ciu --keys "$WRAP_KEYS"
