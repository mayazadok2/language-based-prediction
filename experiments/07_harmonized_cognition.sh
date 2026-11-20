#!/bin/bash
# Experiment 7: the cognitive model refit on the 10 tests both cohorts
# administered (and their mean), main tasks, 1000 Monte Carlo CV splits on the
# same rows and splits as experiment 5.
#
# Runs:   harmonized_cognition_irap, harmonized_cognition_wrap (phase cognitive)
# Feeds:  Supplementary Tables 3-5.
#
# No embeddings.
source "$(dirname "$0")/slurm/runs.sh"

for cohort in irap wrap; do
    run "harmonized_cognition_$cohort" -- --cohort "$cohort" --phase cognitive --cog_battery harmonized
done
