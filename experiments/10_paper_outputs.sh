#!/bin/bash
# Experiment 10: every table and figure of the paper, from the runs of experiments
# 05-09 and the human and LLM annotations (Supplementary Table 11).
#
# Writes: data_paths.PAPER_DIR -- tables.docx (Tables 1-5, Figures 1-2),
#         supplementary.docx (Supplementary Tables 1-16, Figures 1-3), one CSV per
#         table and figure, the figure PNGs and SOURCES.txt.
#
#   experiments/10_paper_outputs.sh            print the sbatch command
#   experiments/10_paper_outputs.sh --submit   submit it
# Or run it directly: python -m src.outputs.make_all [--runs_dir DIR] [--out_dir DIR]
source "$(dirname "$0")/slurm/runs.sh"

CPUS=4 MEM=16G TIME=02:00:00 KIND="${KIND:-cpu}" "$SUBMIT_SH" paper_outputs src.outputs.make_all
