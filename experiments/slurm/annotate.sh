#!/bin/bash
#SBATCH --job-name=annotate
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
# Partition, QOS, time limit and log files are set on the sbatch command line
# by experiments/04_llm_annotation.sh, from data_paths.py.
#
# Runs python -m src.features.annotate with the arguments given to sbatch.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$(python3 -c 'import data_paths; print(data_paths.PYTHON)')
export HF_HOME=$("$PY" -c 'from src.paths import P; print(P.HF_HOME)')
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
echo "node $(hostname), started $(date)"
nvidia-smi -L || true
"$PY" -m src.features.annotate "$@"
echo "finished $(date)"
