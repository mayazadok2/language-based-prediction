# language-based-prediction

Code for *LLM Representations Rival Traditional Predictors and Enhance Multimodal
Prediction of APOE4 and Aβ-Burden*, available at:
https://www.medrxiv.org/content/10.64898/2026.11.09.26367620v2

This code reproduces every table and figure of the
manuscript and its Supplementary Information from the IRAP (Hebrew) and WRAP
(English) Cookie Theft transcripts, cognitive test scores, APOE genotypes and
amyloid PET.

No data are included. WRAP data can be requested at
https://wrap.wisc.edu/data-requests-2/; IRAP data are available on request from
the study's principal investigator (RRS).

## Setup

```bash
pip install -r requirements.txt
cp data_paths.example.py data_paths.py     # then fill in every path
```

`data_paths.py` is the only place a path is written: the raw data, the derived
files, the caches, the run directories and the cluster settings. It is
gitignored. `data_paths.IRAP_CORRECTIONS` names a private JSON file of
per-participant data corrections applied while building the IRAP dataset (see
`src/data/irap.py`).

## Running

The experiments are numbered in the order they run. Each script states what it
writes and which tables and figures depend on it. The model runs (05–09) are
SLURM jobs: each script prints its `sbatch` commands, and submits them with
`--submit`.

| Step | Script | What it does |
|---|---|---|
| 01 | `experiments/01_build_irap_data.sh` | IRAP dataset and transcripts from the raw exports (`src/data/irap.py`) |
| 02 | `experiments/02_build_wrap_data.sh` | WRAP transcripts, dataset and regional PiB DVR (`src/data/wrap.py`) |
| 04 | `experiments/04_llm_annotation.sh` | LLM yes/no and CIU annotation, Qwen3.5-9B on GPU (`src/features/annotate.py`, prompts in `prompts/`) |
| 03 | `experiments/03_text_features.sh` | disfluency and lexical features, then the 13 top-down features (`src/features/`) |
| 05 | `experiments/05_main.sh` | embedding and cognitive models, main tasks; the demographics-only logistic regression |
| 06 | `experiments/06_top_down.sh` | top-down model, main tasks |
| 07 | `experiments/07_harmonized_cognition.sh` | cognitive model on the 10 tests both cohorts share |
| 08 | `experiments/08_visual_amyloid.sh` | WRAP expert visual amyloid rating, all three models |
| 09 | `experiments/09_regional.sh` | regional amyloid (4 regions × Q1/median/Q4), all three models |
| 10 | `experiments/10_paper_outputs.sh` | every table and figure (`src/outputs/make_all.py`) |

Step 03 uses the annotations of step 04, so run 04 before 03.

Every model run is nested Monte Carlo cross-validation: 1,000 random 80/20 splits
grouped by participant (seed 42); within each training portion, Phase 1 selects
the input representation and demographic domains by stratified 5-fold CV, and
Phase 2 tunes the HMDR hyperparameters (α, λ_b, λ_s), both on the F1 of the
positive class. The splits depend only on the seed and the task's rows, so every
model of a task is evaluated on the same splits. A run resumes from its fold
cache, so a long run can be split over several jobs (`JOBS=N`, `--fold_start`).

```bash
python -m src.model.pipeline --help
```

## Paper items

| Paper item | Experiment | Runs | Output file (`data_paths.PAPER_DIR`) |
|---|---|---|---|
| Table 1 | 05 | main_irap, main_wrap | `table1.csv` |
| Table 2, Supplementary Table 6 | 05, 06 | main_*, top_down_* | `table2.csv`, `supplementary_table_6.csv` |
| Table 3 | 05, 06 | main_*, top_down_* | `table3.csv` |
| Figure 1 | 05, 06 | main_*, top_down_* | `figure1.png`, `figure1.csv` |
| Table 4, Supplementary Table 9 | 05, 06 | main_*, top_down_* | `table4.csv`, `supplementary_table_9.csv` |
| Table 5 | 05 | demographics_*, on Table 4's observations | `table5.csv` |
| Table 6 | 03 | — | the feature list in `src/features/top_down.py` |
| Figure 2, Supplementary Table 10 | 09 | regional_* | `figure2.png`, `figure2.csv`, `supplementary_table_10.csv` |
| Supplementary Tables 1–2 | 05 | main_* | `supplementary_table_1.csv`, `supplementary_table_2.csv` |
| Supplementary Tables 3–5 | 05, 06, 07 | main_*, top_down_*, harmonized_cognition_* | `supplementary_table_3.csv` … `_5.csv` |
| Supplementary Table 7, Supplementary Figure 1 | 05, 06 | main_*, top_down_* | `supplementary_table_7.csv`, `supplementary_figure_1.png` |
| Supplementary Table 8 | 08 | visual_amyloid_wrap, visual_amyloid_top_down_wrap | `supplementary_table_8.csv` |
| Supplementary Table 11 | 04 | — (human and LLM annotations) | `supplementary_table_11.csv` |
| Supplementary Table 12, Supplementary Figure 3 | 03, 04, 06 | top_down_* | `supplementary_table_12.csv`, `supplementary_figure_3.png` |
| Supplementary Tables 13–16 | 05, 06 | main_*, top_down_* | `supplementary_table_13.csv` … `_16.csv` |
| Supplementary Figure 2 | — | — | the Cookie Theft picture; included only if `data_paths.COOKIE_THEFT_IMAGE` is set |

All tables and figures are also assembled into `tables.docx` (main text: Tables 1–5,
Figures 1–2) and
`supplementary.docx`. `SOURCES.txt` lists every file the build read. Each
`*_tests.csv` holds the paired t-tests (over the MCCV splits, Benjamini–Hochberg
corrected within each task) behind a table's asterisks.

## Layout

```
data_paths.example.py   template for the private path settings
prompts/                the annotation prompts (11 yes/no, 23 CIU)
experiments/            the numbered steps above; slurm/ holds the job launchers
src/labels.py           task, run and file names shared by every step
src/data/               dataset builders (IRAP, WRAP) and the cognitive scores
src/features/           text features, LLM annotation, the top-down feature table
src/model/              HMDR, embeddings, dimensionality reduction, the MCCV pipeline
src/outputs/            statistics, tables, figures and the Word documents
```
