"""Every path the code reads or writes. Copy to ``data_paths.py`` (gitignored) and fill in.

Nothing else in the repository names a path: code imports this module through
``src.paths``, and the shell and SLURM scripts ask it for their values. The data
are not distributed with the code; see README.md for how to request them.
"""
from pathlib import Path

REPO = Path(__file__).resolve().parent

# --- Environment -------------------------------------------------------------
PYTHON = "/path/to/venv/bin/python"          # interpreter the scripts run with
HF_HOME = "/path/to/huggingface_cache"        # model weights for embeddings and annotation
SLURM_PARTITION = "partition"
SLURM_ACCOUNT = ""                            # empty: no --account
SLURM_QOS = {"gpu": "qos", "cpu": "qos"}  # per kind of job
SLURM_LOG_DIR = REPO / "outputs" / "slurm_logs"

# --- IRAP raw inputs ---------------------------------------------------------
IRAP_RAW_DIR = Path("/path/to/IRAP_data")                 # REDCap and JSNC exports
IRAP_JUDGED_TRANSCRIPTS_DIR = IRAP_RAW_DIR / "judged_transcripts"
IRAP_CORRECTIONS = Path("/path/to/private/irap_corrections.json")  # per-participant fixes
IRAP_REDCAP_FILES = {                          # REDCap exports read by src/data/irap.py
    "logistics": IRAP_RAW_DIR / "IRAP_LogisticsandMRI.csv",
    "coordinator": IRAP_RAW_DIR / "IRAP_Coordinator.csv",
    "neuropsychologist": IRAP_RAW_DIR / "IRAP_Neuropsychologist.csv",
    "happcap": IRAP_RAW_DIR / "HAPPCAP.csv",
    "pet": IRAP_RAW_DIR / "PETAmyloid.csv",
    # the same forms exported with checkbox answers in one column
    "logistics_cb": IRAP_RAW_DIR / "IRAP_LogisticsandMRI_checkbox.csv",
    "coordinator_cb": IRAP_RAW_DIR / "IRAP_Coordinator_checkbox.csv",
    "happcap_logistics_cb": IRAP_RAW_DIR / "HAPPCAP_LogisticsAndMRI_checkbox.csv",
    "happcap_coordinator_cb": IRAP_RAW_DIR / "HAPPCAP_Coordinator_checkbox.csv",
}
IRAP_PET_RESULTS = IRAP_RAW_DIR / "amyloid_results.csv"   # scan dates (JSNC_code, ScanDate, Result)
IRAP_VISIT_STATUS = IRAP_RAW_DIR / "visit_status.csv"     # participant status per JSNC code

# --- WRAP raw inputs ---------------------------------------------------------
WRAP_RAW_DIR = Path("/path/to/WRAP_data")                 # data freeze CSVs
WRAP_TRANSCRIPTS_ZIP = WRAP_RAW_DIR / "transcripts.zip"   # CHAT (.cha) transcripts
WRAP_SPEECH_FEATURES_XLSX = WRAP_RAW_DIR / "speech_features.xlsx"
WRAP_PET_DIR = WRAP_RAW_DIR / "PET"
WRAP_DEMOGRAPHICS = WRAP_RAW_DIR / "Demographics.csv"            # first language (Table 1)
WRAP_CALC_VALUES = WRAP_RAW_DIR / "CompositeScoreCalcValues.csv"  # MMSE total (Table 1)
WRAP_CONSENSUS = WRAP_RAW_DIR / "ConsensusConference.csv"    # cognitive status (Table 1)
WRAP_VISIT_TIMES = WRAP_RAW_DIR / "fqryStatisticalData.csv"      # age at baseline, days since baseline
WRAP_NEUROPSYCH = WRAP_RAW_DIR / "NeuropsychScores.csv"          # the 13 tests
WRAP_COMPOSITE_SCORES = WRAP_RAW_DIR / "CompositeScores.csv"     # WRAP's composites
WRAP_COMPOSITE_COEFS = WRAP_RAW_DIR / "CompositeScoreCoefs.csv"  # reference mean/sd per test
WRAP_PET_PARTICIPANTS = [WRAP_PET_DIR / "pib" / "participants.tsv",  # APOE, education
                         WRAP_PET_DIR / "nav4694" / "participants.tsv"]
WRAP_PIB_VISUAL_RATINGS = WRAP_PET_DIR / "pib" / "derivatives" / "pib_visual_rating" / "pib_visual_ratings.tsv"
WRAP_PIB_DVR = WRAP_PET_DIR / "pib" / "derivatives" / "pib_dvr" / "pib_dvr_aal.tsv"  # regional DVR and composite

# --- Human annotations (alternative annotator test) -------------------------
HUMAN_ANNOTATIONS_DIR = Path("/path/to/human_annotations")
HUMAN_ANNOTATORS = ("annotator_a", "annotator_b", "annotator_c")  # export folder names; reported as annotators 1-3

# --- Annotation ---------------------------------------------------------------
# Row keys (record_id, VisNo) of the WRAP transcripts annotated by hand; the CIU
# prompts are run on these for the alternative annotator test.
WRAP_CIU_SUBSET_KEYS = Path("/path/to/wrap_subset_keys.csv")

# --- Everything the code writes ----------------------------------------------
WORK_DIR = REPO / "work"                      # derived datasets and features
IRAP_DATASET = WORK_DIR / "irap_dataset.csv"
IRAP_TRANSCRIPTS = WORK_DIR / "irap_transcripts.csv"
WRAP_TRANSCRIPTS = WORK_DIR / "wrap_transcripts.csv"
WRAP_DATASET = WORK_DIR / "wrap_dataset.csv"
WRAP_REGIONAL_DATASET = WORK_DIR / "wrap_regional_dataset.csv"
TEXT_FEATURES_DIR = WORK_DIR / "text_features"
DICTABERT_CACHE = REPO / "cache" / "dictabert" / "he"  # Hebrew parses, keyed by text (a shelve file)
ANNOTATIONS_DIR = WORK_DIR / "annotations"
TOP_DOWN_FEATURES = {"irap": WORK_DIR / "top_down" / "irap_top_down_features.csv",
                     "wrap": WORK_DIR / "top_down" / "wrap_top_down_features.csv"}
EMBEDDING_CACHE_DIR = {"irap": REPO / "cache" / "irap", "wrap": REPO / "cache" / "wrap"}
RUNS_DIR = REPO / "runs"
PAPER_DIR = REPO / "outputs" / "paper"
COOKIE_THEFT_IMAGE = None                     # optional; Supplementary Figure 2 is left out without it
