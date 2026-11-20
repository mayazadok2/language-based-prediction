#!/bin/bash
# Experiment 5: the embedding and cognitive models on the main tasks (APOE4 and
# the three amyloid quartile tasks), 1000 Monte Carlo CV splits per cohort.
#
# Runs:   main_irap, main_wrap (phases embedding + cognitive)
# Feeds:  Table 1, Tables 2-4, Figure 1, Supplementary Tables 1-2, 6-7, 9 and 13-16,
#         Supplementary Figure 1.
#
# The GPU job only extracts embeddings missing from the cache; the HMDR fits
# run on CPU, one split per worker (the more CPUs the better; see slurm/runs.sh).
source "$(dirname "$0")/slurm/runs.sh"

for cohort in irap wrap; do
    job=$(extract "$cohort")
    run "main_$cohort" "$job" -- --cohort "$cohort"
done
