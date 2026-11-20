"""Shared model vocabulary: domains, labels, feature sets, HP grids, and one HMDR fit."""
import logging

import numpy as np
import pandas as pd

from src.data.cognition import (WRAP_COG_FEATURE_SETS, WRAP_RAW_TEST_COLS,  # noqa: F401
                                 WRAP_RAW_TEST_Z_COLS, wrap_completeness_mask)
from src.model.hmdr import HMDRModel, prepare_domain_data

logger = logging.getLogger(__name__)

# --- Inner-CV hyperparameter grid ----------------------------------------------
# Searched jointly, keeping lambda_b >= lambda_s and not alpha == lambda_b == lambda_s.
ALPHA_GRID = [0.05, 0.1, 0.5, 1.0]
LAMBDA_B_GRID = [0.01, 0.05, 0.1, 0.5, 1.0]
LAMBDA_S_GRID = [0.01, 0.05, 0.1, 0.5, 1.0]


def hp_candidates(fixed_hp):
    """The Phase-2 grid, plus the fixed Phase-1 HPs if the grid lacks them."""
    grid = [(a, lb, ls) for a in ALPHA_GRID for lb in LAMBDA_B_GRID for ls in LAMBDA_S_GRID
            if lb >= ls and not (a == lb == ls)]
    if tuple(fixed_hp) not in set(grid):
        grid.append(tuple(fixed_hp))
    return grid


# --- Domains ----------------------------------------------------------------------
#: Demographic groupings HMDR can use as domains. The order is the screening
#: order, which breaks ties between equally scored configurations.
DOMAIN_CONTEXTS = ["sex_group", "sex_edu_group", "sex_age_group", "sex_age_edu_group",
                   "native_group", "sex_native_group", "sex_age_native_group"]

# --- Scan-to-speech gap -------------------------------------------------------------
DAYS_PER_YEAR = 365.25
#: IRAP: the gap is (recording date - scan date). WRAP: the dataset's signed gap.
IRAP_GAP_DATE_COLS = ("date_ctpd", "pet_date")
GAP_SOURCE_COLS = ["pib_visit_minus_scan_years", "time_difference_any_visit_pet"]
#: Signed gap (years, visit minus scan), a numeric feature of the amyloid tasks.
GAP_FEATURE_COL = "gap_years"
#: WRAP's PiB DVR scans are matched to visits on their own, so the tasks cut
#: from them carry their own gap.
PIB_INDEX_GAP_SOURCE_COL = "pib_index_visit_minus_scan_years"
PIB_INDEX_GAP_FEATURE_COL = "gap_years_pib_index"

# --- Cognitive batteries -------------------------------------------------------------
#: IRAP's 13 neuropsychological test z-scores.
COGNITIVE_TEST_COLS = [
    "block_design_total_raw_score_z",
    "digit_span_for_total_raw_score_z",
    "dsst_total_raw_score_2_min_z",
    "number_letter_total_raw_score_z",
    "ravlt_raw_score_t8_z",
    "ravlt_raw_score_t9_z",
    "ravlt_total_learning_sum_1_to_5_z",
    "similarities_total_raw_score_z",
    "tmt_a_time_z",
    "tmt_b_time_z",
    "verbal_fluency_animals_raw_total_z",
    "verbal_fluency_phonemic_avg_raw_score_z",
    "vocabulary_total_raw_score_z",
]
IRAP_COG_FEATURE_SETS = {
    1: ["overall_cognition_z"],
    4: ["episodic_z", "executive_z", "language_z", "wm_z"],
    13: COGNITIVE_TEST_COLS,
}

COG_FEATURE_SETS = {"irap": IRAP_COG_FEATURE_SETS, "wrap": WRAP_COG_FEATURE_SETS}

#: The harmonized battery: the 10 tests both cohorts administered (IRAP's 13
#: without Block Design, Similarities and Vocabulary), and their mean.
HARMONIZED_COG_TEST_COLS = [c for c in COGNITIVE_TEST_COLS if c not in (
    "block_design_total_raw_score_z", "similarities_total_raw_score_z",
    "vocabulary_total_raw_score_z")]
HARMONIZED_GLOBAL_COL = "harmonized_cognition_z"
HARMONIZED_COG_FEATURE_SETS = {"harm1": [HARMONIZED_GLOBAL_COL],
                               "harm10": list(HARMONIZED_COG_TEST_COLS)}


def add_harmonized_cognition(df):
    """Add the mean of the 10 harmonized z-scores (NaN unless all 10 are present)."""
    df = df.copy()
    df[HARMONIZED_GLOBAL_COL] = df[HARMONIZED_COG_TEST_COLS].mean(axis=1, skipna=False)
    return df


# --- Domain and gap columns -------------------------------------------------------------
def irap_speech_scan_gap_years(df):
    """IRAP's signed (recording - scan) gap in years, or None without the dates."""
    speech_col, scan_col = IRAP_GAP_DATE_COLS
    if speech_col not in df.columns or scan_col not in df.columns:
        return None
    speech = pd.to_datetime(df[speech_col], errors="coerce")
    scan = pd.to_datetime(df[scan_col], errors="coerce")
    gap = (speech - scan).dt.days / DAYS_PER_YEAR
    return None if gap.notna().sum() == 0 else gap


def add_domain_columns(df):
    """Add the domain groupings and the gap features (missing inputs stay NaN)."""
    df = df.copy()
    if "info04_sex" in df.columns:
        df["sex_group"] = df["info04_sex"].map({1: "male", 2: "female"})
    if "info06_age" in df.columns:
        df["age_over_60"] = (df["info06_age"] > 60).astype(int)
    if "occup01_edu" in df.columns:
        df["occup01_edu_bsc_plus"] = (df["occup01_edu"] >= 16).astype(int)

    if "sex_group" in df.columns and "occup01_edu_bsc_plus" in df.columns:
        edu_label = df["occup01_edu_bsc_plus"].map({0: "no_bsc", 1: "bsc_plus"})
        df["sex_edu_group"] = df["sex_group"].astype(str) + "_" + edu_label.astype(str)
        df.loc[df["sex_group"].isna() | edu_label.isna(), "sex_edu_group"] = np.nan
    if "sex_group" in df.columns and "age_over_60" in df.columns:
        age_label = df["age_over_60"].map({0: "under60", 1: "over60"})
        df["sex_age_group"] = df["sex_group"].astype(str) + "_" + age_label.astype(str)
        df.loc[df["sex_group"].isna() | age_label.isna(), "sex_age_group"] = np.nan
    if "is_native" in df.columns:
        df["native_group"] = df["is_native"].map({1: "native", 0: "non_native"})
    if "sex_age_group" in df.columns and "occup01_edu_bsc_plus" in df.columns:
        edu_label = df["occup01_edu_bsc_plus"].map({0: "no_bsc", 1: "bsc_plus"})
        df["sex_age_edu_group"] = df["sex_age_group"].astype(str) + "_" + edu_label.astype(str)
        df.loc[df["sex_age_group"].isna() | edu_label.isna(), "sex_age_edu_group"] = np.nan
    if "sex_group" in df.columns and "native_group" in df.columns:
        df["sex_native_group"] = df["sex_group"].astype(str) + "_" + df["native_group"].astype(str)
        df.loc[df["sex_group"].isna() | df["native_group"].isna(), "sex_native_group"] = np.nan
    if "sex_age_group" in df.columns and "native_group" in df.columns:
        df["sex_age_native_group"] = (df["sex_age_group"].astype(str) + "_"
                                      + df["native_group"].astype(str))
        df.loc[df["sex_age_group"].isna() | df["native_group"].isna(),
               "sex_age_native_group"] = np.nan

    gap = irap_speech_scan_gap_years(df)
    if gap is not None:
        df[GAP_FEATURE_COL] = gap
    else:
        gap_src = next((c for c in GAP_SOURCE_COLS if c in df.columns), None)
        if gap_src is not None:
            df[GAP_FEATURE_COL] = pd.to_numeric(df[gap_src], errors="coerce")
    if PIB_INDEX_GAP_SOURCE_COL in df.columns:
        df[PIB_INDEX_GAP_FEATURE_COL] = pd.to_numeric(df[PIB_INDEX_GAP_SOURCE_COL],
                                                      errors="coerce")
    return df


# --- Labels -----------------------------------------------------------------------------
REGIONS = ("cingulate", "frontal", "parietal", "temporal")
SPLITS = ("median", "Q1", "Q4")
IRAP_SUVR_REGION_COLS = {"cingulate": "abpetsuvr02_cingulate",
                         "frontal": "abpetsuvr03_frontal",
                         "parietal": "abpetsuvr04_parietal",
                         "temporal": "abpetsuvr05_temporal"}
WRAP_PIB_REGION_COLS = {roi: f"pib_dvr_{roi}" for roi in REGIONS}
PIB_INDEX_COL = "pib_index"

#: Quartile cuts of WRAP's PiB DVR composite: the 25th/50th/75th percentiles of
#: all 831 valid scans in the DVR table, so a scan's label does not depend on
#: which rows a run models.
PIB_INDEX_QUARTILE_CUTS = (1.0461321631839555, 1.0919127713876726, 1.2361287714694364)

#: task -> (source column, split). Every source but pib_index is cut into
#: quartiles in-sample (pd.qcut over the rows passed to build_labels).
QUANTILE_TASKS = {
    **{f"amyloid_{s}": ("abpetsuvr09_totalroi", s) for s in SPLITS},
    **{f"{roi}_{s}": (col, s) for roi, col in IRAP_SUVR_REGION_COLS.items() for s in SPLITS},
    **{f"pib_index_{s}": (PIB_INDEX_COL, s) for s in SPLITS},
    **{f"pib_{roi}_{s}": (col, s) for roi, col in WRAP_PIB_REGION_COLS.items() for s in SPLITS},
}
#: Tasks read directly from a 0/1 column.
BINARY_TASKS = ("apoe_result", "amyloid_pib")
TASKS = [*BINARY_TASKS, *QUANTILE_TASKS]

_SPLIT_MAPS = {"median": {"Q1": 0, "Q2": 0, "Q3": 1, "Q4": 1},
               "Q1": {"Q1": 1, "Q2": 0, "Q3": 0, "Q4": 0},
               "Q4": {"Q1": 0, "Q2": 0, "Q3": 0, "Q4": 1}}


def build_labels(df, task):
    """The task's 0/1 label for each row of *df* (NaN where its source is missing).

    In-sample quartile cuts are taken over the rows of *df*, so callers pass
    exactly the rows they model.
    """
    if task in BINARY_TASKS:
        if task not in df.columns:
            raise KeyError(f"Column '{task}' not found in DataFrame.")
        return df[task].copy()
    if task not in QUANTILE_TASKS:
        raise ValueError(f"Unknown task '{task}'.")

    col, split = QUANTILE_TASKS[task]
    if col not in df.columns:
        raise KeyError(f"Column '{col}' not found in DataFrame.")
    vals = pd.to_numeric(df[col], errors="coerce")
    names = ["Q1", "Q2", "Q3", "Q4"]
    if col == PIB_INDEX_COL:
        c25, c50, c75 = PIB_INDEX_QUARTILE_CUTS
        quartiles = pd.cut(vals.dropna(), bins=[-np.inf, c25, c50, c75, np.inf], labels=names)
    else:
        quartiles = pd.qcut(vals.dropna(), q=4, labels=names)
    q_series = pd.Series(np.nan, index=df.index, dtype=object)
    q_series.loc[quartiles.index] = quartiles.values
    return q_series.map(_SPLIT_MAPS[split])


#: WRAP amyloid tasks -> the |visit - scan| gap (days) that gates them.
TASK_GAP_DAYS_COLS = {
    "amyloid_pib": "amyloid_pib_gap_days",
    **{f"pib_index_{s}": "pib_index_gap_days" for s in SPLITS},
    **{f"pib_{roi}_{s}": "pib_index_gap_days" for roi in REGIONS for s in SPLITS},
}


def gap_feature_for_task(task):
    """The gap feature an amyloid task is fit with (None for APOE)."""
    if task == "apoe_result":
        return None
    if TASK_GAP_DAYS_COLS.get(task) == "pib_index_gap_days":
        return PIB_INDEX_GAP_FEATURE_COL
    return GAP_FEATURE_COL


# --- One HMDR fit -------------------------------------------------------------------------
def fit_and_eval(train_df, test_df, feature_cols, domain_col, target_col,
                 alpha, lambda_b, lambda_s, id_col=None):
    """Fit HMDR on *train_df* and score *test_df*.

    Rows missing a feature are dropped. Returns y_true / y_pred / y_prob (and
    the *id_col* values as "ids"), grouped by domain, or None if the fit fails.
    """
    train_df = train_df.dropna(subset=feature_cols)
    test_df = test_df.dropna(subset=feature_cols)
    if train_df.empty or test_df.empty:
        return None

    X_list, y_list, domain_labels = prepare_domain_data(train_df, target_col, feature_cols,
                                                        domain_col)
    if not X_list:
        return None
    try:
        model = HMDRModel(alpha=alpha, lambda_b=lambda_b, lambda_s=lambda_s)
        model.fit(X_list, y_list, domain_labels)
    except Exception as exc:
        logger.warning("HMDRModel.fit failed: %s", exc)
        return None

    results = {"y_true": [], "y_pred": [], "y_prob": []}
    if id_col is not None:
        results["ids"] = []
    for domain, grp in test_df.groupby(domain_col):
        X_test = grp[feature_cols].values.astype(float)
        results["y_true"].extend(grp[target_col].values)
        results["y_pred"].extend(model.predict(X_test, domain_label=domain))
        results["y_prob"].extend(model.predict_proba(X_test, domain_label=domain)[:, 1])
        if id_col is not None:
            results["ids"].extend(grp[id_col].values)
    return results
