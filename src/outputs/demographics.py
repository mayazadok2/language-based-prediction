"""Table 1 (IRAP against WRAP) and Supplementary Tables 1-2 (each task's
positive against its negative class), over the observations the models were
scored on.

Continuous variables: mean (SD), Welch's t-test. Binary: n (%), Pearson's
chi-square without continuity correction, or Fisher's exact test (p only) when
an expected count is below 5. A variable missing for some observations gets an
"NA, n" row; an observation with no recorded cognitive status counts as
unimpaired.
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.labels import MAIN_TASKS, VISIT_KEY
from src.outputs import sources

NA_ROW = "    NA, n"
MIN_EXPECTED = 5
GAP = ("Scan-speech gap, years, mean (SD)", "scan_speech_gap_years", "continuous")
#: (row label, column (or one per cohort), kind)
TASK_VARIABLES = [
    ("Age, mean (SD)", "info06_age", "continuous"),
    ("Female, n (%)", "is_female", "binary"),
    ("Education, years, mean (SD)", "occup01_edu", "continuous"),
    ("Native Hebrew speakers, n (%)", "is_native", "binary"),
    ("Native English speakers, n (%)", "is_native_english", "binary"),
    ("MMSE, mean (SD)", "mmse_total_score_raw", "continuous"),
    ("Cognitively impaired, n (%)", "is_impaired", "binary"),
]
COHORT_VARIABLES = [
    ("Age, mean (SD)", "info06_age", "continuous"),
    ("Female, n (%)", "is_female", "binary"),
    ("Education, years, mean (SD)", "occup01_edu", "continuous"),
    ("Native speakers, n (%)", ("is_native", "is_native_english"), "binary"),
    ("MMSE, mean (SD)", "mmse_total_score_raw", "continuous"),
    ("APOE4 carriers, n (%)", "apoe_result", "binary"),
    ("Cognitively impaired, n (%)", "is_impaired", "binary"),
    GAP,
]
COLUMNS = ["Variable", "A", "B", "Statistic", "p"]


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["is_female"] = (out["info04_sex"] == 2).astype(float)
    out["is_impaired"] = (out["cognitive_status"] == "impaired").astype(float)
    return out


def _test(left: pd.Series, right: pd.Series, kind: str) -> tuple[str, float]:
    """(statistic text, p), two-sided."""
    if kind == "binary":
        table = [[int(left.sum()), len(left) - int(left.sum())],
                 [int(right.sum()), len(right) - int(right.sum())]]
        if stats.contingency.expected_freq(table).min() < MIN_EXPECTED:
            return "", stats.fisher_exact(table).pvalue
        res = stats.chi2_contingency(table, correction=False)
        return f"χ²({res.dof}) = {res.statistic:.2f}", res.pvalue
    res = stats.ttest_ind(left, right, equal_var=False)
    return f"t({res.df:.1f}) = {res.statistic:.2f}", res.pvalue


def _summary(v: pd.Series, kind: str) -> str:
    if kind == "continuous":
        return f"{v.mean():.1f} ({v.std():.1f})"
    n = int(v.sum())
    return f"{n} ({n / len(v) * 100:.1f}%)" if len(v) else ""


def compare(left: pd.DataFrame, right: pd.DataFrame, variables) -> pd.DataFrame:
    """Rows [Variable, A, B, Statistic, p, p_value] comparing two groups. A
    variable neither group has is left out; one only one group has gets no test."""
    left, right = _prepare(left), _prepare(right)

    def column(df, col):
        return next((c for c in ((col,) if isinstance(col, str) else col) if c in df.columns), None)

    rows = [["N", str(len(left)), str(len(right)), "", "", np.nan]]
    for label, col, kind in variables:
        lc, rc = column(left, col), column(right, col)
        if lc is None and rc is None:
            continue
        lv = left[lc].dropna() if lc else pd.Series(dtype=float)
        rv = right[rc].dropna() if rc else pd.Series(dtype=float)
        stat, p_text, p = "", "", np.nan
        if lc and rc:
            stat, p = _test(lv, rv, kind)
            p_text = "<0.001" if p < 0.001 else f"{p:.3f}"
        rows.append([label, _summary(lv, kind) if lc else "", _summary(rv, kind) if rc else "",
                     stat, p_text, p])
        l_na = len(left) - len(lv) if lc else 0
        r_na = len(right) - len(rv) if rc else 0
        if l_na or r_na:
            rows.append([NA_ROW, str(l_na) if lc else "", str(r_na) if rc else "", "", "", np.nan])
    return pd.DataFrame(rows, columns=COLUMNS + ["p_value"])


def cohort_sample(cohort: str) -> pd.DataFrame:
    """Every observation scored in any main task, once; an observation keeps the
    copy that carries a scan-speech gap (APOE4 has no scan)."""
    frames = []
    for _, task in MAIN_TASKS[cohort]:
        df = sources.evaluated(cohort, f"main_{cohort}", task)
        if task == "apoe_result":
            df = df.assign(scan_speech_gap_years=np.nan)
        frames.append(df)
    pooled = pd.concat(frames, ignore_index=True)
    pooled["_has_gap"] = pooled["scan_speech_gap_years"].notna().astype(int)
    return (pooled.sort_values("_has_gap", ascending=False, kind="stable")
            .drop_duplicates(subset=["record_id", VISIT_KEY[cohort]])
            .drop(columns=["_has_gap", "label"]))


def table1() -> pd.DataFrame:
    """Table 1: IRAP against WRAP."""
    out = compare(cohort_sample("irap"), cohort_sample("wrap"), COHORT_VARIABLES)
    return out.rename(columns={"A": "IRAP", "B": "WRAP"})


def per_task(cohort: str) -> list[tuple[str, pd.DataFrame]]:
    """Supplementary Tables 1-2: [(task, rows)], positive against negative."""
    out = []
    for _, task in MAIN_TASKS[cohort]:
        df = sources.evaluated(cohort, f"main_{cohort}", task)
        variables = TASK_VARIABLES + ([] if task == "apoe_result" else [GAP])
        rows = compare(df[df["label"] == 1], df[df["label"] == 0], variables)
        out.append((task, rows.rename(columns={"A": "Positive", "B": "Negative"})))
    return out
