#!/bin/bash
# Experiment 01: build the IRAP dataset and transcript table from the raw REDCap
# and JSNC exports and the judged transcripts (src/data/irap.py). Light; runs in
# well under a minute on one CPU.
#
# Writes: data_paths.IRAP_DATASET     one row per recorded visit (keys, demographics,
#                                     cognitive scores, APOE, amyloid PET, transcript)
#         data_paths.IRAP_TRANSCRIPTS the unnormalized transcripts (text features)
# Feeds:  every IRAP result -- Table 1, Tables 2-5, Figures 1-2, Supplementary
#         Tables 1-7 and 9-16, Supplementary Figures 1 and 3.
#
#   experiments/01_build_irap_data.sh                 # default outputs
#   experiments/01_build_irap_data.sh --out_dir DIR   # write elsewhere
set -euo pipefail
cd "$(dirname "$0")/.."
PY=$(python3 -c 'import data_paths; print(data_paths.PYTHON)')
"$PY" -m src.data.irap "$@"
