#!/bin/bash
# Experiment 6: the top-down model (HMDR on the 13 top-down text features) on the
# main tasks, 1000 Monte Carlo CV splits, the same splits as experiment 5.
#
# Runs:   top_down_irap, top_down_wrap (phase top_down)
# Feeds:  Tables 2-4, Figure 1, Supplementary Tables 3-7, 9 and 12-16,
#         Supplementary Figures 1 and 3.
#
# Needs the top-down feature tables (experiments/03 and 04). No embeddings.
source "$(dirname "$0")/slurm/runs.sh"

for cohort in irap wrap; do
    run "top_down_$cohort" -- --cohort "$cohort" --phase top_down
done
