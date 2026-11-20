#!/bin/bash
# Experiment 8: WRAP's expert visual amyloid rating, with the embedding,
# cognitive and top-down models, 1000 Monte Carlo CV splits.
#
# Runs:   visual_amyloid_wrap (embedding + cognitive),
#         visual_amyloid_top_down_wrap (top_down)
# Feeds:  Supplementary Table 8.
source "$(dirname "$0")/slurm/runs.sh"

TASKS=$(tasks VISUAL_AMYLOID_TASKS)
job=$(extract wrap)
run visual_amyloid_wrap "$job" -- --cohort wrap --tasks $TASKS
run visual_amyloid_top_down_wrap -- --cohort wrap --phase top_down --tasks $TASKS
