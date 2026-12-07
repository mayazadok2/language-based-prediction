"""Names shared by the experiments and the paper outputs: tasks, runs and files.

Every task uses one class convention, 1 = Positive. For a Q1 task the positive
class is the lowest quartile.
"""

COHORTS = ("irap", "wrap")
COHORT_NAMES = {"irap": "IRAP", "wrap": "WRAP"}

# --- Tasks, as (row label, task key), in the order the tables list them -------
IRAP_MAIN_TASKS = [
    ("APOE4", "apoe_result"),
    ("SUVR Q1", "amyloid_Q1"),
    ("SUVR Median", "amyloid_median"),
    ("SUVR Q4", "amyloid_Q4"),
]
WRAP_MAIN_TASKS = [
    ("APOE4", "apoe_result"),
    ("PiB Q1", "pib_index_Q1"),
    ("PiB Median", "pib_index_median"),
    ("PiB Q4", "pib_index_Q4"),
]
MAIN_TASKS = {"irap": IRAP_MAIN_TASKS, "wrap": WRAP_MAIN_TASKS}

#: WRAP's expert visual amyloid rating (Supplementary Table 8).
VISUAL_AMYLOID_TASKS = [("Amyloid Burden\n(expert visual rating)", "amyloid_pib")]

#: The four cortical regions of the regional analysis (Figure 2).
REGIONS = {"cingulate": "Cingulate", "frontal": "Frontal",
           "parietal": "Parietal", "temporal": "Temporal"}
_SPLITS = (("Q1", "Q1"), ("median", "Median"), ("Q4", "Q4"))
#: IRAP: regional SUVR. WRAP: regional PiB DVR (``pib_<region>``).
REGIONAL_TASKS = {
    "irap": [(f"{name} {label}", f"{region}_{split}")
             for region, name in REGIONS.items() for split, label in _SPLITS],
    "wrap": [(f"{name} {label}", f"pib_{region}_{split}")
             for region, name in REGIONS.items() for split, label in _SPLITS],
}

CLASS_LABELS = {0: "Negative", 1: "Positive"}

# --- Models ---------------------------------------------------------------------
COG_SHORT, EMB_SHORT, TOP_DOWN_SHORT = "Cog", "Emb", "Top-down"
COG_LABEL, EMB_LABEL, TOP_DOWN_LABEL = "Cognitive model", "Embedding model", "Top-down model"

# --- Runs -----------------------------------------------------------------------
#: Each run's directory name under data_paths.RUNS_DIR. The phases a run holds
#: are files ``<phase>_predictions.csv`` (PREDICTIONS below).
RUNS = {
    # experiments/05_main.sh: embedding and cognitive models, main tasks
    "main_irap": "main_irap",
    "main_wrap": "main_wrap",
    # experiments/05_main.sh: the demographics-only reference (Table 5)
    "demographics_irap": "demographics_irap",
    "demographics_wrap": "demographics_wrap",
    # experiments/06_top_down.sh
    "top_down_irap": "top_down_irap",
    "top_down_wrap": "top_down_wrap",
    # experiments/07_harmonized_cognition.sh
    "harmonized_cognition_irap": "harmonized_cognition_irap",
    "harmonized_cognition_wrap": "harmonized_cognition_wrap",
    # experiments/08_visual_amyloid.sh
    "visual_amyloid_wrap": "visual_amyloid_wrap",
    "visual_amyloid_top_down_wrap": "visual_amyloid_top_down_wrap",
    # experiments/09_regional.sh
    "regional_irap": "regional_irap",
    "regional_wrap": "regional_wrap",
    "regional_top_down_irap": "regional_top_down_irap",
    "regional_top_down_wrap": "regional_top_down_wrap",
}
PHASES = ("embedding", "cognitive", "top_down", "demographics")
PREDICTIONS = "{phase}_predictions.csv"
#: Columns of every predictions file (plus the cohort's key column:
#: ``redcap_event_name`` for IRAP, ``VisNo`` for WRAP, and the scan-gap column
#: for amyloid tasks).
PREDICTION_COLUMNS = ["task", "fold_id", "record_id", "obs_id", "y_true",
                      "final_pred", "final_prob", "final_config"]
VISIT_KEY = {"irap": "redcap_event_name", "wrap": "VisNo"}
