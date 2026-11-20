"""What the outputs read: the runs' predictions, the observations each task was
scored on (joined back to the cohort's dataset), and the cut points shown under
the quartile tasks. Every file read is recorded for SOURCES.txt."""
import functools
from pathlib import Path

import numpy as np
import pandas as pd

from src.labels import PREDICTIONS, RUNS, VISIT_KEY
from src.model.engine import IRAP_SUVR_REGION_COLS
from src.paths import P

#: Set by make_all: where the runs are.
RUNS_DIR: Path = P.RUNS_DIR
#: Every input file read, in order.
READ: list[Path] = []

_COLUMNS = ("task", "fold_id", "record_id", "obs_id", "y_true", "final_pred", "final_prob",
            "redcap_event_name", "VisNo", "pib_index_gap_days", "amyloid_pib_gap_days")

#: The dataset column each quartile task is cut on (cut in-sample, except
#: WRAP's PiB composite, which has fixed cuts).
IRAP_REGION_COLUMNS = IRAP_SUVR_REGION_COLS
IRAP_TOTAL_SUVR = "abpetsuvr09_totalroi"
#: Quartiles of all valid PiB DVR composite scans, the WRAP main tasks' cuts.
PIB_INDEX_CUTS = (1.0461321631839555, 1.0919127713876726, 1.2361287714694364)
#: WRAP's scan-to-visit gap, per amyloid measure.
WRAP_GAP_COLUMNS = {"pib": "pib_index_gap_days", "amyloid_pib": "amyloid_pib_gap_days"}
DAYS_PER_YEAR = 365.25


def _note(path: Path) -> Path:
    path = Path(path)
    if path not in READ:
        READ.append(path)
    return path


@functools.lru_cache(maxsize=6)
def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(_note(path), usecols=lambda c: c in _COLUMNS,
                     dtype={"record_id": str, "task": "category"})
    return df


def predictions(run: str, phase: str, task: str) -> pd.DataFrame:
    """One task's rows of a run's ``<phase>_predictions.csv``."""
    df = _read(RUNS_DIR / RUNS[run] / PREDICTIONS.format(phase=phase))
    return df[df["task"] == task].reset_index(drop=True)


def has_task(run: str, phase: str, task: str) -> bool:
    path = RUNS_DIR / RUNS[run] / PREDICTIONS.format(phase=phase)
    return path.exists() and task in set(_read(path)["task"].unique())


@functools.lru_cache(maxsize=2)
def dataset(path: Path) -> pd.DataFrame:
    return pd.read_csv(_note(path), dtype={"record_id": str, "participant_id": str},
                       low_memory=False)


def _wrap_gap_column(task: str) -> str | None:
    if task == "amyloid_pib":
        return WRAP_GAP_COLUMNS["amyloid_pib"]
    return WRAP_GAP_COLUMNS["pib"] if task.startswith("pib_") else None


def evaluated(cohort: str, run: str, task: str, data_file: Path | None = None) -> pd.DataFrame:
    """The observations *run* scored on *task* (its embedding predictions,
    deduplicated), joined to the cohort's dataset, with ``label`` (the run's
    y_true), ``scan_speech_gap_years`` and, for WRAP, nativeness, MMSE total and
    cognitive status from the raw files."""
    preds = predictions(run, "embedding", task)
    visit = VISIT_KEY[cohort]
    gap_col = _wrap_gap_column(task) if cohort == "wrap" else None
    cols = ["record_id", "obs_id", "y_true", visit] + ([gap_col] if gap_col else [])
    obs = preds[cols].drop_duplicates()
    if cohort == "irap":
        data = dataset(data_file or P.IRAP_DATASET)
        merged = obs.merge(data, on=["record_id", "redcap_event_name"], how="left",
                           indicator=True)
    else:
        data = dataset(data_file or P.WRAP_DATASET)
        data = data.drop(columns=[c for c in data.columns if c in {"y_true", "obs_id", gap_col}])
        merged = obs.merge(data, left_on=["record_id", "VisNo"],
                           right_on=["participant_id", "VisNo"], how="left", indicator=True)
    if (merged["_merge"] != "both").any():
        raise SystemExit(f"{cohort} {task}: {int((merged['_merge'] != 'both').sum())} scored "
                         "observations are not in the dataset")
    merged = merged.drop(columns="_merge")
    merged["label"] = merged["y_true"].astype(int)
    if cohort == "irap":
        speech = pd.to_datetime(merged["date_ctpd"], errors="coerce")
        scan = pd.to_datetime(merged["pet_date"], errors="coerce")
        gap = (speech - scan).dt.days / DAYS_PER_YEAR
        if gap.notna().sum() == 0:
            gap = pd.to_numeric(merged["time_difference_any_visit_pet"], errors="coerce")
        merged["scan_speech_gap_years"] = gap.abs()
        merged["cognitive_status"] = _irap_status(merged)
    else:
        merged = _wrap_raw(merged)
        merged["scan_speech_gap_years"] = (pd.to_numeric(merged[gap_col], errors="coerce")
                                           / DAYS_PER_YEAR if gap_col else np.nan)
    return merged


#: Cognitive status, collapsed to impaired / unimpaired. IRAP stages it off the
#: global CDR (0 unimpaired, >= 0.5 impaired), WRAP by its consensus conference.
WRAP_IMPAIRED = ("Clinical_MCI", "Impaired_Not_MCI", "Dementia")
WRAP_STATUSES = ("Cog_Unimpaired_Stable", "Cog_Unimpaired_Declining", *WRAP_IMPAIRED)


def _irap_status(df: pd.DataFrame) -> pd.Series:
    cdr = pd.to_numeric(df["cdr_total_final"], errors="coerce")
    return pd.Series(np.where(cdr.isna(), None, np.where(cdr == 0, "unimpaired", "impaired")),
                     index=df.index, dtype=object)


def _wrap_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Nativeness (first language: ``frstlang``, else ``Lang``; 1 = English), the
    MMSE total and the consensus diagnosis at the speech visit."""
    demo = pd.read_csv(_note(P.WRAP_DEMOGRAPHICS), dtype=str)
    for col in ("frstlang", "Lang"):
        demo[col] = pd.to_numeric(demo[col], errors="coerce")
    demo["first_language"] = demo["frstlang"].fillna(demo["Lang"])
    demo = demo.drop_duplicates(subset="WRAPNo")
    out = df.merge(demo[["WRAPNo", "first_language"]], left_on="participant_id",
                   right_on="WRAPNo", how="left")
    out["is_native_english"] = (out["first_language"] == 1).astype(float)
    out.loc[out["first_language"].isna(), "is_native_english"] = np.nan
    out = out.drop(columns=["WRAPNo", "first_language"])

    keys = pd.MultiIndex.from_arrays([out["participant_id"].astype(str),
                                      pd.to_numeric(out["VisNo"], errors="coerce").astype("Int64")])

    def by_visit(path: Path, column: str) -> pd.DataFrame:
        raw = pd.read_csv(_note(path), dtype=str, usecols=["WRAPNo", "VisNo", column])
        raw["participant_id"] = raw["WRAPNo"].astype(str)
        raw["VisNo"] = pd.to_numeric(raw["VisNo"], errors="coerce").astype("Int64")
        return (raw.dropna(subset=["VisNo"]).drop_duplicates(subset=["participant_id", "VisNo"])
                .set_index(["participant_id", "VisNo"]))

    calc = by_visit(P.WRAP_CALC_VALUES, "mmsetot")
    out["mmse_total_score_raw"] = pd.to_numeric(calc["mmsetot"], errors="coerce").reindex(
        keys).to_numpy()
    cc = by_visit(P.WRAP_CONSENSUS, "Calculated_Consensus_dx")
    dx = cc["Calculated_Consensus_dx"].where(cc["Calculated_Consensus_dx"].isin(WRAP_STATUSES))
    dx = dx.reindex(keys).to_numpy()
    out["cognitive_status"] = pd.Series(
        np.where(pd.isna(dx), None, np.where(pd.Series(dx).isin(WRAP_IMPAIRED), "impaired",
                                             "unimpaired")), index=out.index, dtype=object)
    return out


def _quartile_cut(values: pd.Series, split: str) -> str:
    vals = pd.to_numeric(values, errors="coerce").dropna()
    q = {"Q1": 0.25, "median": 0.5, "Q4": 0.75}[split]
    return f"{'≤' if split == 'Q1' else '>'}{vals.quantile(q):.3f}"


def main_cuts() -> dict:
    """task -> its cut point as printed: IRAP's total-ROI SUVR quartiles over the
    main run's SUVR Median rows, WRAP's fixed PiB composite cuts."""
    irap = evaluated("irap", "main_irap", "amyloid_median")
    cuts = {f"amyloid_{s}": _quartile_cut(irap[IRAP_TOTAL_SUVR], s)
            for s in ("Q1", "median", "Q4")}
    for split, value in zip(("Q1", "median", "Q4"), PIB_INDEX_CUTS):
        cuts[f"pib_index_{split}"] = f"{'≤' if split == 'Q1' else '>'}{value:.3f}"
    return cuts


def regional_cuts(cohort: str, tasks: list[str]) -> dict:
    """task -> its cut point, each region cut over its own task's scored rows."""
    run = f"regional_{cohort}"
    out = {}
    for task in tasks:
        region, split = task.rsplit("_", 1)
        if cohort == "irap":
            col, data = IRAP_REGION_COLUMNS[region], P.IRAP_DATASET
        else:
            col, data = f"pib_dvr_{region.removeprefix('pib_')}", P.WRAP_REGIONAL_DATASET
        out[task] = _quartile_cut(evaluated(cohort, run, task, data)[col], split)
    return out
