#!/bin/bash
# Experiment 03: the top-down model's features.
#   1. src/features/text_features.py: disfluencies and lexical measures of every
#      transcript -> data_paths.TEXT_FEATURES_DIR/<cohort>_text_features.csv.
#      IRAP's are parsed with DictaBERT-parse; parses are cached in
#      data_paths.DICTABERT_CACHE. With an empty cache the parse takes a few
#      minutes on CPU: submit this script through SLURM instead
#      (experiments/slurm/submit.sh, KIND=cpu).
#   2. src/features/top_down.py: those features joined to the yes/no and CIU
#      annotations of experiment 04 (data_paths.ANNOTATIONS_DIR) ->
#      data_paths.TOP_DOWN_FEATURES. Run this script again after re-annotating.
#
# Needs:  experiments 01 and 02 (datasets, transcripts) and 04 (annotations).
# Feeds:  every top-down result -- Tables 2-4, Figures 1-2, Supplementary Tables
#         3-10 and 12-16, Supplementary Figures 1 and 3.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=$(python3 -c 'import data_paths; print(data_paths.PYTHON)')
"$PY" -m src.features.text_features
"$PY" -m src.features.top_down
