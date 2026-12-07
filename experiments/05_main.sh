#!/bin/bash
# Experiment 5: the embedding and cognitive models on the main tasks (APOE4 and
# the three amyloid quartile tasks), 1000 Monte Carlo CV splits per cohort.
#
# Runs:   main_irap, main_wrap (phases embedding + cognitive)
#         demographics_irap, demographics_wrap (phase demographics: L1 logistic
#         regression on age, sex and education, C = 1, the same splits)
# Feeds:  Table 1, Tables 2-5, Figure 1, Supplementary Tables 1-2, 6-7, 9 and 13-16,
#         Supplementary Figure 1.
#
# The GPU job only extracts embeddings missing from the cache; the HMDR fits
# run on CPU, one split per worker (the more CPUs the better; see slurm/runs.sh).
# The demographics runs are a few minutes of CPU.
source "$(dirname "$0")/slurm/runs.sh"

for cohort in irap wrap; do
    job=$(extract "$cohort")
    run "main_$cohort" "$job" -- --cohort "$cohort"
    KIND=cpu CPUS=2 MEM=8G TIME=00:30:00 \
        run "demographics_$cohort" -- --cohort "$cohort" --phase demographics
done
