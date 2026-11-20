#!/bin/bash
# Experiment 02: build the WRAP transcript table and datasets from the WRAP data
# freeze (src/data/wrap.py). Light; runs in seconds on one CPU.
#
# Writes: data_paths.WRAP_TRANSCRIPTS       one row per .cha transcript (text features)
#         data_paths.WRAP_DATASET           one row per transcript: demographics, APOE,
#                                           amyloid (8-year scan-to-visit cap), cognition
#         data_paths.WRAP_REGIONAL_DATASET  the dataset plus the four regional PiB DVRs
# Feeds:  every WRAP result -- Table 1, Tables 2-5, Figures 1-2, Supplementary
#         Tables 1-16, Supplementary Figures 1 and 3; the regional dataset feeds
#         Figure 2 and Supplementary Table 10.
#
#   experiments/02_build_wrap_data.sh                 # default outputs
#   experiments/02_build_wrap_data.sh --out_dir DIR   # write elsewhere
set -euo pipefail
cd "$(dirname "$0")/.."
PY=$(python3 -c 'import data_paths; print(data_paths.PYTHON)')
"$PY" -m src.data.wrap "$@"
