"""Cognitive scores shared by the two cohorts' datasets and the model.

The 13 neuropsychological tests both datasets carry under the same names, their
domain scores, and WRAP's own battery: 10 test z-scores against WRAP's
cognitively unimpaired reference and four of its published composites.
"""
import pandas as pd
from scipy.stats import zscore

#: The 13 tests, by domain.
DOMAINS = {
    "episodic": ["ravlt_total_learning_sum_1_to_5", "ravlt_raw_score_t8", "ravlt_raw_score_t9"],
    "executive": ["tmt_a_time", "tmt_b_time", "block_design_total_raw_score",
                  "dsst_total_raw_score_2_min"],
    "wm": ["digit_span_for_total_raw_score", "number_letter_total_raw_score"],
    "language": ["similarities_total_raw_score", "vocabulary_total_raw_score",
                 "verbal_fluency_phonemic_avg_raw_score", "verbal_fluency_animals_raw_total"],
}
TEST_COLUMNS = [c for cols in DOMAINS.values() for c in cols]
#: Timed tests: faster is better, so their z-scores are sign-flipped.
TIME_TESTS = ["tmt_a_time", "tmt_b_time"]
DOMAIN_SCORE_COLUMNS = [f"{d}_z" for d in DOMAINS] + ["overall_cognition_z"]


def cognitive_scores(df: pd.DataFrame) -> pd.DataFrame:
    """z-score each test over ``df`` (time tests flipped so higher is better), then
    average by domain and the four domains overall. A mean is NA if any part is."""
    for col in TEST_COLUMNS:
        df[f"{col}_z"] = zscore(df[col], nan_policy="omit")
    for col in TIME_TESTS:
        df[f"{col}_z"] = -df[f"{col}_z"]
    for domain, cols in DOMAINS.items():
        df[f"{domain}_z"] = df[[f"{c}_z" for c in cols]].mean(axis=1, skipna=False)
    df["overall_cognition_z"] = df[[f"{d}_z" for d in DOMAINS]].mean(axis=1, skipna=False)
    return df


# --- WRAP's own battery ---------------------------------------------------------
#: WRAP's 10 raw tests behind its composites (CompositeScoreCalcValues columns).
WRAP_RAW_TEST_COLS = ["ttotal", "wmsrtot", "bvmttot", "drraw", "wmsrtot2", "bvmtdel",
                      "trlb", "flucfl", "waisrtot", "mmsetot"]
WRAP_RAW_TEST_Z_COLS = [f"wrap_z_{c}" for c in WRAP_RAW_TEST_COLS]
#: WRAP's cognitive feature sets: four of its published composites and the 10 tests.
WRAP_COG_FEATURE_SETS = {
    "domain_cfl": ["z_imm_lrn", "z_del_rec", "z_exec_fn_cfl"],
    "pacc3_ds": ["z_pacc3_ds"],
    "pacc4_ds_mmse": ["z_pacc4_ds_mmse"],
    "pacc5_cfl": ["z_pacc5_cfl"],
    "raw10": WRAP_RAW_TEST_Z_COLS,
}
WRAP_COMPOSITE_Z_COLS = [c for name, cols in WRAP_COG_FEATURE_SETS.items()
                         if name != "raw10" for c in cols]


def wrap_completeness_mask(df: pd.DataFrame) -> pd.Series:
    """WRAP rows with all 10 test z-scores (which also completes every composite)."""
    cols = [c for c in WRAP_RAW_TEST_Z_COLS if c in df.columns]
    if not cols:
        return pd.Series(False, index=df.index)
    return df[cols].notna().all(axis=1)
