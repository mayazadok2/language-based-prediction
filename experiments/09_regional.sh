#!/bin/bash
# Experiment 9: the four cortical regions (cingulate, frontal, parietal,
# temporal) x Q1 / median / Q4, regional SUVR in IRAP and regional PiB DVR in
# WRAP, with the embedding, cognitive and top-down models, 1000 Monte Carlo CV
# splits.
#
# Runs:   regional_irap, regional_wrap (embedding + cognitive),
#         regional_top_down_irap, regional_top_down_wrap (top_down)
# Feeds:  Figure 2, Supplementary Table 10.
source "$(dirname "$0")/slurm/runs.sh"

for cohort in irap wrap; do
    TASKS=$(tasks "REGIONAL_TASKS['$cohort']")
    job=$(extract "$cohort")
    run "regional_$cohort" "$job" -- --cohort "$cohort" --tasks $TASKS
    run "regional_top_down_$cohort" -- --cohort "$cohort" --phase top_down --tasks $TASKS
done
