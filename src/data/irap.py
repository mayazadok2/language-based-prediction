"""Build the IRAP dataset and transcript table from the raw exports.

    python -m src.data.irap [--out_dir DIR]

Writes ``P.IRAP_DATASET`` (one row per recorded Cookie-Theft visit: keys,
demographics, cognitive scores, APOE, amyloid PET and the normalized transcript)
and ``P.IRAP_TRANSCRIPTS`` (the unnormalized transcript of every recording, with
the transcribers' marks for fillers, false starts and repetitions left in).
With ``--out_dir`` both files go there instead, under the same names.

Inputs (all from data_paths): the REDCap exports ``P.IRAP_REDCAP_FILES``, the
amyloid-results and participant-status sheets ``P.IRAP_PET_RESULTS`` and
``P.IRAP_VISIT_STATUS``, the judged transcripts in ``P.IRAP_JUDGED_TRANSCRIPTS_DIR``
and the corrections file ``P.IRAP_CORRECTIONS``.

Upstream of this script, and done by hand: each recording was transcribed
independently by two transcribers, the two word-level transcripts were aligned in
time, and a judge settled every disagreement. The judged file (one row per word;
columns ``start, end, transcriber_a_str, transcriber_b_str, judge``) is the input
here. Its name is ``NNNN II Wn Rr CTPD ddmmyy``: participant number, initials,
visit (``W``\\ n = IRAP wave n, ``H``\\ n = HAPPCAP visit), room and recording date.

Steps
-----
1. Participants: sex and date of birth (one value per participant; where visits
   disagree, the most frequent value), study status, first language, APOE-e4
   carrier status and the amyloid PET scan (SUVR per region, scan date).
2. Visits: the visit date of every REDCap event, the Cookie-Theft recording flag,
   education, CDR, MMSE and the 13 neuropsychological tests.
3. Transcripts: speaker turns (interviewer speech is written between ``$`` signs),
   segments, the participant's words joined into one string; one transcript per
   visit (a second recording of the same visit loses to the one dated closer to
   the visit).
4. Integration: age at the visit, z-scores of the 13 tests over every visit (time
   tests sign-flipped so higher is better), four domain means and their mean, the
   PET scan's distance from the participant's nearest visit, and the recorded
   visits joined to their transcripts.

Corrections file
----------------
A JSON object; every kind is applied generically by the code below:

- ``participant_values``: {record_id: {column: value}} -- sex or date of birth set
  by hand where the exports disagree.
- ``first_language_age``: {record_id: {column: value}} -- language questionnaire
  answers completed by hand.
- ``first_language``: {record_id: language code} -- first language set by hand.
- ``keep_excluded``: record_ids kept although their status is "excluded".
- ``pet_id_remaps``: {PET record_id: record_id} -- scans filed under another ID.
- ``redcap_values``: [{table, record_id, redcap_event_name, values}] -- REDCap
  fields filled in by hand before the questionnaires are read.
- ``transcript_skip``: judged files left out (duplicates, re-takes, annotated copies).
- ``transcript_renames``: {judged file: file name} -- files whose name on disk is
  wrong; the corrected name is used everywhere, including the output.
- ``transcript_read_as``: {judged file: name to parse} -- the visit is read from the
  corrected name; the output keeps the file's own name.
- ``transcript_keys``: {judged file: {record_id, redcap_event_name, room, date_ctpd}}
  -- keys given directly for names that cannot be parsed.
- ``transcript_cohort_suffix``: {file stem: n} -- HAPPCAP recordings whose record_id
  ends in ``_0n`` instead of ``_02``.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.cognition import TEST_COLUMNS, cognitive_scores
from src.paths import P

warnings.simplefilter("ignore", category=pd.errors.DtypeWarning)

KEYS = ["record_id", "redcap_event_name"]
#: REDCap's placeholder for questionnaires added to the protocol after a visit.
NO_DATA = "אין DATA.  שאלונים שנכנסו בשלב מאוחר יותר."
#: Column of the participant-status sheet holding the record_id.
STATUS_ID_COLUMN = "קוד JSNC"


PET_COLUMNS = ["abpetsuvr09_totalroi", "abpetsuvr02_cingulate", "abpetsuvr03_frontal",
               "abpetsuvr04_parietal", "abpetsuvr05_temporal", "abpetsuvr06_precuneus",
               "abpetsuvr07_orbital", "abpetsuvr08_poscingulate"]

#: Questionnaires read per visit: (name, IRAP table, HAPPCAP table, column prefix,
#: IRAP date columns, HAPPCAP date columns, columns kept in the dataset).
_BLOCK_DATES = ["block_design_start_time", "block_design_finish_time"] + [
    f"block_design_{s}_{i:02}" for i in range(1, 15) for s in ("start", "finish")]
_TMT_DATES = ["tmt_start_time", "tmt_a_start", "tmt_a_finish", "tmt_b_start", "tmt_b_finish"]
QUESTIONNAIRES = [
    ("ctpd", "coordinator_cb", "happcap_coordinator_cb", "ctpd",
     ["ctpd02_consent_date"], ["ctpd02_consent_date"], ["ctpd04_recorded"]),
    ("occup", "coordinator_cb", "happcap_coordinator_cb", "occup",
     ["occup_date"], ["occup_date"], ["occup01_edu"]),
    ("ravlt", "neuropsychologist", "happcap", "ravlt",
     ["ravlt_start_time"], ["ravlt_start_time"],
     ["ravlt_raw_score_t8", "ravlt_raw_score_t9", "ravlt_total_learning_sum_1_to_5"]),
    ("dsst", "neuropsychologist", "happcap", "dsst",
     ["dsst_start_time", "dsst_finish_time"], ["dsst_start_time", "dsst_finish_time"],
     ["dsst_total_raw_score_2_min"]),
    ("tmt", "neuropsychologist", "happcap", "tmt", _TMT_DATES, _TMT_DATES,
     ["tmt_a_time", "tmt_b_time"]),
    ("mmse", "neuropsychologist", "happcap", "mmse_",
     ["mmse_start_time", "mmse_finish_time"], ["mmse_start_time"], ["mmse_total_score_raw"]),
    ("digit_span", "neuropsychologist", "happcap", "digit_span",
     ["digit_span_start_time", "digit_span_finish_time"],
     ["digit_span_start_time", "digit_span_finish_time"], []),
    ("block_design", "neuropsychologist", "happcap", "block_design", _BLOCK_DATES, _BLOCK_DATES,
     ["block_design_total_raw_score"]),
    ("fluency", "neuropsychologist", "happcap", ["fluency", "verbal_fluency"],
     ["verbal_fluency_start_time", "verbal_fluency_finish_time"],
     ["verbal_fluency_start_time", "verbal_fluency_finish_time"],
     ["verbal_fluency_animals_raw_total"]),
    ("number_letter", "neuropsychologist", "happcap", "number_letter",
     ["number_letter_start_time", "number_letter_finish_time"],
     ["number_letter_start_time", "number_letter_finish_time"],
     ["number_letter_total_raw_score"]),
    ("similarities", "neuropsychologist", "happcap", ["similarities", "sum_similrts"],
     ["similarities_start_time", "similarities_finish_time"],
     ["similarities_start_time", "similarities_finish_time"],
     ["similarities_total_raw_score"]),
    ("vocabulary", "neuropsychologist", "happcap", ["vocabulary", "sum_vocabulary"],
     ["vocabulary_start_time", "vocabulary_finish_time"],
     ["vocabulary_start_time", "vocabulary_finish_time"],
     ["vocabulary_total_raw_score"]),
]
#: Prefixes whose all-zero rows with no completion status are blanked (see _blank_unfilled).
UNFILLED_PREFIXES = ["ctpd", "ravlt", "dsst", "tmt", "mmse_", "digit_span", "block_design",
                     "fluency", "verbal_fluency", "number_letter", "similarities", "sum_similrts",
                     "vocabulary", "sum_vocabulary"]

#: Dataset columns, in order.
DATASET_COLUMNS = (
    ["record_id", "redcap_event_name", "visit_number", "info10_visitdate", "ctpd04_recorded",
     "occup01_edu", "cdr_total_final",
     "ravlt_raw_score_t8", "ravlt_raw_score_t9", "ravlt_total_learning_sum_1_to_5",
     "dsst_total_raw_score_2_min", "tmt_a_time", "tmt_b_time", "mmse_total_score_raw",
     "block_design_total_raw_score", "verbal_fluency_animals_raw_total",
     "number_letter_total_raw_score", "similarities_total_raw_score",
     "vocabulary_total_raw_score",
     "info04_sex", "info06_age", "is_native", *PET_COLUMNS, "apoe_result",
     "episodic_z", "executive_z", "wm_z", "language_z", "overall_cognition_z",
     *[f"{c}_z" for c in TEST_COLUMNS],
     "pet_date", "time_difference_any_visit_pet",
     "filename", "participant_string", "room", "date_ctpd"])
TRANSCRIPT_COLUMNS = ["filename", "participant_string", "record_id", "redcap_event_name",
                      "room", "date_ctpd"]


# --------------------------------------------------------------------------- #
# Reading REDCap
# --------------------------------------------------------------------------- #
def _roundtrip(df: pd.DataFrame) -> pd.DataFrame:
    """Write to CSV and read back, so every column gets the type its text implies."""
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return pd.read_csv(buf, low_memory=False)


def _to_date(value):
    if pd.isna(value):
        return pd.NaT
    try:
        return pd.to_datetime(value, errors="raise")
    except Exception:
        raise ValueError(f"Invalid date format: {value}")


def select(df: pd.DataFrame, prefix=None, date_columns=None) -> pd.DataFrame:
    """One questionnaire from a REDCap export.

    Keeps study record_ids (``<n>_0<d>``), drops empty logistics events, keeps the
    columns starting with ``prefix`` and drops rows where all of them (except the
    ``*complete`` status fields) are empty, then parses ``date_columns``.
    """
    df = df[df["record_id"].astype(str).str.match(r"^\d+_0\d$")]
    others = df.columns.difference(KEYS)
    empty = df[others].isna().all(axis=1)
    df = df.loc[~((df["redcap_event_name"] == "logistics_arm_1") & empty)].copy()
    if isinstance(prefix, str):
        prefix = [prefix]
    if prefix:
        check = [c for c in df.columns if any(c.startswith(p) for p in prefix)
                 and not c.endswith("complete") and c not in KEYS]
    else:
        check = [c for c in df.columns if c not in KEYS and not c.endswith("complete")]
    df = df.dropna(how="all", subset=check)
    if prefix:
        keep = [c for c in df.columns if any(c.startswith(p) for p in prefix)] + KEYS
        df = df.loc[:, [c for c in keep if c in df.columns]]
    for col in date_columns or []:
        df[col] = pd.to_datetime(df[col], errors="coerce")
        df.loc[:, col] = df[col].apply(_to_date).astype("datetime64[ns]")
    return df


def _align_types(a: pd.DataFrame, b: pd.DataFrame) -> None:
    """Cast the shared columns whose types differ to text, so the two can be merged."""
    for col in set(a.columns) & set(b.columns):
        if a[col].dtype != b[col].dtype:
            a[col] = a[col].astype(str)
            b[col] = b[col].astype(str)


def combine(irap: pd.DataFrame, happcap: pd.DataFrame) -> pd.DataFrame:
    """The IRAP and HAPPCAP versions of one questionnaire as one table."""
    _align_types(irap, happcap)
    return pd.merge(irap, happcap, how="outer")


def one_value_per_participant(irap: pd.DataFrame, happcap: pd.DataFrame | None,
                              columns: list[str]):
    """One value per participant of columns that should not change between visits.

    HAPPCAP values take precedence over IRAP ones on the same event. Where visits
    disagree the last non-missing value is kept and every value is listed in the
    second table returned.
    """
    if happcap is not None:
        df = pd.merge(irap, happcap, on=KEYS, how="outer", suffixes=("_irap", "_happcap"))
        for col in columns:
            df[col] = df.get(f"{col}_happcap", pd.Series()).combine_first(
                df.get(f"{col}_irap", pd.Series()))
    else:
        df = irap.copy()
    ids = df["record_id"].unique()
    out = pd.DataFrame({"record_id": ids})
    disagreements = []
    for col in columns:
        values = []
        for pid in ids:
            rows = df[df["record_id"] == pid][["record_id", "redcap_event_name", col]]
            distinct = rows[col].dropna().unique()
            if len(distinct) == 0:
                values.append(None)
            elif len(distinct) == 1:
                values.append(distinct[0])
            else:
                values.append(rows[col].dropna().iloc[-1])
                for _, row in rows.iterrows():
                    disagreements.append({"record_id": pid, "column": col,
                                          "redcap_event_name": row["redcap_event_name"],
                                          "value": row[col]})
        out[col] = values
    disagreements = (pd.DataFrame(disagreements).dropna(subset=["value"])
                     if disagreements else pd.DataFrame())
    return out, disagreements


def load_tables(corrections: dict) -> dict[str, pd.DataFrame]:
    """Every REDCap export, with the hand-filled values applied."""
    tables = {name: pd.read_csv(path) for name, path in P.IRAP_REDCAP_FILES.items()}
    # Participant-level fields are read from the HAPPCAP export as it is.
    tables["happcap_participants"] = tables["happcap"].copy()
    # HAPPCAP names a few status fields differently; align them with IRAP's.
    happcap = tables["happcap"].drop(columns=["ravlt_delayed_go_back_to_ravlt_complete",
                                              "lm_delayed_go_back_to_lm_logical_memory_complete"])
    happcap = happcap.replace(NO_DATA, np.nan).rename(columns={
        "tmt_trail_making_test_complete": "tmt_trail_making_test_ab_complete",
        "digit_span_waisiii_complete": "digit_span_complete",
        "bnt_boston_naming_test_short_version_complete": "bnt_short_boston_naming_test_complete",
        "vocabulary_complete": "vocabulary_waisiii_complete"})
    tables["happcap"] = happcap
    for name in ("happcap_logistics_cb", "happcap_coordinator_cb"):
        tables[name] = tables[name].replace(NO_DATA, np.nan)
    for fix in corrections["redcap_values"]:
        df = tables[fix["table"]]
        rows = (df["record_id"] == fix["record_id"]) & (
            df["redcap_event_name"] == fix["redcap_event_name"])
        df.loc[rows, list(fix["values"])] = list(fix["values"].values())
    return tables


# --------------------------------------------------------------------------- #
# Participants
# --------------------------------------------------------------------------- #
def _first_language(row) -> dict:
    ages = [row[f"lang02_age{i}"] for i in range(1, 6) if pd.notna(row[f"lang02_age{i}"])]
    langs = [row[f"lang01_whichlang{i}"] for i in range(1, 6) if pd.notna(row[f"lang02_age{i}"])]
    if not ages or not langs:
        return {"mothertongue_age": None, "mothertongue": None}
    return {"mothertongue_age": min(ages), "mothertongue": langs[int(np.argmin(ages))]}


def native_hebrew(tables: dict, corrections: dict) -> pd.DataFrame:
    """``is_native``: 1 if the language learned earliest is Hebrew (code 1)."""
    lang = [select(tables[t], "lang", ["lang_date"])
            for t in ("coordinator", "happcap_participants")]
    for col in ["lang011_othr2", "lang011_othr3", "lang011_othr4", "lang011_othr5"]:
        for df in lang:
            if col in df.columns:
                df[col] = df[col].astype(str)
    languages = pd.merge(lang[0], lang[1], how="outer").dropna(subset=["lang0a_langnum"])
    for pid, values in corrections["first_language_age"].items():
        for col, value in values.items():
            languages.loc[languages["record_id"] == pid, col] = value
    first = languages.apply(_first_language, axis=1)
    languages[["mothertongue_age", "mothertongue"]] = pd.DataFrame(first.tolist(),
                                                                   index=languages.index)
    fixed = corrections["first_language"]
    languages.loc[languages["record_id"].isin(fixed.keys()), "mothertongue"] = (
        languages["record_id"].map(fixed))
    languages["is_native"] = [1 if lang_ == 1 else 0 for lang_ in languages["mothertongue"]]
    out, _ = one_value_per_participant(languages, None, ["is_native"])
    return out


def pet_scans(tables: dict, corrections: dict) -> pd.DataFrame:
    """One amyloid PET scan per participant: regional SUVRs and the scan date."""
    pet = tables["pet"].groupby("record_id").first().reset_index()
    pet = pet[pet["record_id"].str.endswith(("02", "07")) & ~pet["record_id"].str.startswith("00")]
    pet = pet.dropna(axis=1, how="all").drop(columns=["redcap_event_name"])
    conflicting = pet[(pet["info07_visitdate"] != pet["pet_date"])
                      & pet["info07_visitdate"].notna() & pet["pet_date"].notna()]
    if len(conflicting):
        raise SystemExit(f"{len(conflicting)} PET records have two different scan dates")
    pet["pet_date"] = pet["pet_date"].combine_first(pet["info07_visitdate"])
    pet = pet.drop(columns=["info07_visitdate"])
    pet["record_id"] = pet["record_id"].replace(corrections["pet_id_remaps"])

    # Scan dates missing from REDCap come from the amyloid-results sheet.
    sheet = pd.read_csv(P.IRAP_PET_RESULTS).dropna(subset=["Result"])
    scan_dates = (sheet[["JSNC_code", "ScanDate"]].dropna()
                  .assign(ScanDate=lambda d: pd.to_datetime(d["ScanDate"], errors="coerce",
                                                            dayfirst=True))
                  .dropna(subset=["ScanDate"])
                  .drop_duplicates(subset=["JSNC_code"], keep="first")
                  .set_index("JSNC_code")["ScanDate"])
    pet["pet_date"] = pd.to_datetime(pet["pet_date"], errors="coerce", dayfirst=True)
    missing = pet["pet_date"].isna()
    pet.loc[missing, "pet_date"] = pet.loc[missing, "record_id"].map(scan_dates)
    return pet[["record_id", "pet_date", *PET_COLUMNS]]


def apoe(tables: dict) -> pd.DataFrame:
    """``apoe_result``: 1 for an e4 carrier. HAPPCAP stores the genotype; IRAP the result."""
    happcap = tables["happcap_participants"].copy()
    happcap["apoe_result"] = happcap["apoe_results"].apply(
        lambda x: 1 if x in [3, 5, 6] else (0 if x in [1, 2, 4] else pd.NA))
    irap = select(tables["logistics"], "apoe", ["apoe_takingdate"])
    happcap = select(happcap, "apoe", ["apoe_takingdate"])
    out, _ = one_value_per_participant(irap, happcap, ["apoe_results", "apoe_result"])
    return out[["record_id", "apoe_result"]]


def participants(tables: dict, corrections: dict) -> pd.DataFrame:
    """One row per participant: sex, date of birth, first language, APOE and PET."""
    logistics = tables["logistics"].copy()
    happcap = tables["happcap_participants"].copy()
    for df in (logistics, happcap):
        df["info10_visitdate"] = pd.to_datetime(df["info10_visitdate"], errors="coerce",
                                                dayfirst=True)
    general = [select(df, ["info", "general_info"], ["info05_dob", "info10_visitdate"])
               for df in (logistics, happcap)]
    people, disagreements = one_value_per_participant(general[0], general[1],
                                                      ["info04_sex", "info05_dob"])
    # Where visits disagree on sex or date of birth, the most frequent value.
    vote = (disagreements.groupby(["record_id", "column"])["value"]
            .agg(lambda x: x.value_counts().idxmax()).reset_index())
    for _, row in vote.iterrows():
        people.loc[people["record_id"] == row["record_id"], row["column"]] = row["value"]
    for pid, values in corrections["participant_values"].items():
        for col, value in values.items():
            people.loc[people["record_id"] == pid, col] = value

    status = pd.read_csv(P.IRAP_VISIT_STATUS).rename(columns={STATUS_ID_COLUMN: "record_id"})
    for _, row in status.iterrows():
        people.loc[people["record_id"] == row["record_id"], "Status"] = row["Status"]
    people["Status"] = people["Status"].fillna("finished happcap visits")

    occup = [select(tables[t], "occup", ["occup_date"])
             for t in ("coordinator", "happcap_participants")]
    occup, _ = one_value_per_participant(occup[0], occup[1], ["occup01_edu"])
    people = pd.merge(people, occup[["record_id"]], how="outer")
    people = pd.merge(people, native_hebrew(tables, corrections), how="outer")
    people = pd.merge(people, pet_scans(tables, corrections), how="left")
    people = pd.merge(people, apoe(tables), how="outer")

    excluded = (people["Status"] == "excluded") & ~people["record_id"].isin(
        corrections["keep_excluded"])
    people = people[~excluded]
    return _roundtrip(people[["record_id", "info04_sex", "info05_dob", "Status", "is_native",
                              "pet_date", *PET_COLUMNS, "apoe_result"]])


# --------------------------------------------------------------------------- #
# Visits
# --------------------------------------------------------------------------- #
def _ravlt_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute the RAVLT summary scores from the trial scores."""
    t = {i: df[f"ravlt_raw_score_t{i}"] for i in range(1, 10)}
    df["ravlt_total_learning_sum_1_to_5"] = t[1] + t[2] + t[3] + t[4] + t[5]
    df["ravlt_total_learning_corrected_sum_1_to_5_minus_5_1"] = (
        df["ravlt_total_learning_sum_1_to_5"] - 5 * t[1])
    df["ravlt_learning_rate_5_minus_1"] = t[5] - t[1]
    df["ravlt_proactive_interference_1_minus_6"] = t[1] - t[6]
    df["ravlt_retroactive_interference_5_minus_7"] = t[5] - t[7]
    df["ravlt_retention_5_minus_8"] = t[5] - t[8]
    df["ravlt_retrieval_efficiency_9_minus_8"] = t[9] - t[8]
    df["ravlt_total_repetition"] = sum(df[f"ravlt_repetition_t{i}"] for i in range(1, 9))
    df["ravlt_total_intrusions"] = sum(df[f"ravlt_intrusion_t{i}"] for i in range(1, 9))
    return df


def _tmt_times(df: pd.DataFrame) -> pd.DataFrame:
    """Use the hand-written TMT time where the computed one is 0."""
    for part in ("a", "b"):
        col, written = f"tmt_{part}_time", f"tmt_{part}_time_written"
        df[col] = df.apply(lambda r: r[written] if r[col] == 0 and r[written] != 0 else r[col],
                           axis=1)
    df["tmt_b_to_a_ratio_raw_score"] = df.apply(
        lambda r: round(r["tmt_b_time"] / r["tmt_a_time"], 2) if r["tmt_a_time"] != 0 else None,
        axis=1)
    return df


def _blank_unfilled(full: pd.DataFrame) -> pd.DataFrame:
    """A test whose fields are all 0 and whose completion status is empty was not
    given: its fields become missing. Likewise a status of 0 on an all-empty test."""
    for prefix in UNFILLED_PREFIXES:
        cols = [c for c in full.columns if c.startswith(prefix)]
        if not cols:
            continue
        status = [c for c in cols if c.endswith("_complete")]
        data = [c for c in cols if c not in status]
        all_zero = (full[data] == 0).all(axis=1)
        all_na = full[data].isna().all(axis=1)
        if status:
            status_zero = full[status[0]] == 0
            status_na = full[status[0]].isna()
        else:
            status_zero = pd.Series(False, index=full.index)
            status_na = pd.Series(True, index=full.index)
        not_given = all_zero & status_na
        status_only = all_na & status_zero
        full.loc[not_given, data] = full.loc[not_given, data].replace(0, np.nan)
        full.loc[status_only, status] = full.loc[status_only, status].replace(0, np.nan)
    return full


def visits(tables: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every REDCap visit with a visit date.

    Returns (``full``, ``kept``): ``full`` carries every field of the questionnaires
    read and is the population the test z-scores are computed over; ``kept`` holds
    the dataset's per-visit columns as entered in REDCap.
    """
    full = combine(select(tables["logistics_cb"], ["info", "general_info"],
                          ["info05_dob", "info10_visitdate"]),
                   select(tables["happcap_logistics_cb"], ["info", "general_info"],
                          ["info05_dob", "info10_visitdate"]))
    full = full[KEYS + ["info10_visitdate"]].dropna(subset="info10_visitdate")
    full["info10_visitdate"] = pd.to_datetime(full["info10_visitdate"], errors="coerce")
    full = full.sort_values(by=["record_id", "info10_visitdate"])
    full["visit_number"] = full.groupby("record_id").cumcount() + 1
    kept = full[KEYS + ["visit_number", "info10_visitdate"]]

    neuro = tables["neuropsychologist"].copy()
    happcap = tables["happcap"].copy()
    for df in (neuro, happcap):
        _ravlt_totals(df)
        _tmt_times(df)
    sources = dict(tables, neuropsychologist=neuro, happcap=happcap)
    for name, irap_t, happcap_t, prefix, irap_dates, happcap_dates, columns in QUESTIONNAIRES:
        q = combine(select(sources[irap_t], prefix, irap_dates),
                    select(sources[happcap_t], prefix, happcap_dates))
        full = pd.merge(full, q, how="outer")
        if columns:
            kept = pd.merge(kept, q[KEYS + columns], how="outer")
        if name == "ravlt":
            for col in ("ravlt_recog_total_correct_answers_written", "ravlt_raw_score_t9_all_cor"):
                full["ravlt_raw_score_t9"] = full["ravlt_raw_score_t9"].fillna(full[col])
            full["ravlt_total_learning_sum_1_to_5"] = sum(
                full[f"ravlt_raw_score_t{i}"] for i in range(1, 6))
        if name == "fluency":
            # The three letters' total over 3, to weigh like the single animal category.
            full["verbal_fluency_phonemic_avg_raw_score"] = (
                full["verbal_fluency_phonemic_total_raw_score"] / 3)

    # CDR is in the IRAP export only.
    cdr = select(tables["neuropsychologist"], "cdr")
    _align_types(full, cdr)
    full = pd.merge(full, cdr, how="outer")
    kept = pd.merge(kept, cdr[KEYS + ["cdr_total_final"]], how="outer")

    status = pd.read_csv(P.IRAP_VISIT_STATUS).rename(columns={STATUS_ID_COLUMN: "record_id"})
    controls = status.loc[status["Status"] == "HC", "record_id"]
    full = full[~full["record_id"].isin(controls) & full["info10_visitdate"].notna()]
    kept = kept[~kept["record_id"].isin(controls) & kept["info10_visitdate"].notna()]
    full = _blank_unfilled(full.replace(NO_DATA, np.nan))
    kept = kept.replace(NO_DATA, np.nan)
    return _roundtrip(full), _roundtrip(kept)


# --------------------------------------------------------------------------- #
# Transcripts
# --------------------------------------------------------------------------- #
def speaker_turns(df: pd.DataFrame) -> pd.DataFrame:
    """One row per judged word, labelled participant or interviewer (``$...$``)."""
    df = df.copy()
    df["judge"] = df["judge"].fillna("").astype(str).str.strip()
    df = df.assign(judge=df["judge"].str.split()).explode("judge").dropna(subset=["judge"])
    rows, inside, dollars = [], False, 0
    for start, end, text in zip(df["start"], df["end"], df["judge"]):
        n = text.count("$")
        if not inside and n >= 1:
            first = text.find("$")
            before, interviewer = text[:first].strip(), text[first:]
            if before:
                rows.append({"start": start, "end": end, "judge": before,
                             "speaker": "participant"})
            rows.append({"start": start, "end": end, "judge": interviewer,
                         "speaker": "interviewer"})
            dollars = interviewer.count("$")
            inside = dollars % 2 == 1
            continue
        if inside:
            rows.append({"start": start, "end": end, "judge": text, "speaker": "interviewer"})
            dollars += n
            if dollars % 2 == 0:
                inside = False
            continue
        rows.append({"start": start, "end": end, "judge": text, "speaker": "participant"})
    return pd.DataFrame(rows)


def _seconds(t: str) -> float:
    h, m, s = t.replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def segments(df: pd.DataFrame) -> pd.DataFrame:
    """Join consecutive words of one speaker that share a start or an end time."""
    df = df.copy()
    df["start_s"] = df["start"].apply(_seconds)
    df["end_s"] = df["end"].apply(_seconds)
    df = df.sort_values(["start_s", "end_s"]).reset_index(drop=True)
    merged = []
    cur = {"start_s": df.loc[0, "start_s"], "end_s": df.loc[0, "end_s"],
           "judges": [df.loc[0, "judge"]], "speaker": df.loc[0, "speaker"]}
    for i in range(1, len(df)):
        row = df.loc[i]
        if ((row["start_s"] == cur["start_s"] or row["end_s"] == cur["end_s"])
                and row["speaker"] == cur["speaker"]):
            cur["end_s"] = max(cur["end_s"], row["end_s"])
            cur["judges"].append(row["judge"])
        else:
            merged.append(cur)
            cur = {"start_s": row["start_s"], "end_s": row["end_s"],
                   "judges": [row["judge"]], "speaker": row["speaker"]}
    merged.append(cur)
    return pd.DataFrame([{"judge": " ".join(s["judges"]), "speaker": s["speaker"]}
                         for s in merged])


def normalize(df: pd.DataFrame, remove_marks: bool) -> pd.DataFrame:
    """Drop spreadsheet error tokens; with ``remove_marks`` also drop non-verbal
    annotations (``<...>``, ``(...)``, ``[...]``) and transcription symbols."""
    df = df.copy()
    j = df["judge"].astype(str).str.replace(r"(?<!\S)#?NAME\?(?!\S)", "", regex=True)
    j = j.str.replace(r"\s{2,}", " ", regex=True).str.strip()
    if remove_marks:
        for pat in (r"<[^>]*>", r"\([^)]*\)", r"\[[^\]]*\]"):
            j = j.str.replace(pat, "", regex=True)
        j = j.str.replace(r"\s+", " ", regex=True).str.strip()
        for pat in (r"<SN>", r"<CN>", r"\(\(", r"\)\)", r"[()]",
                    r"~", r"\+", r"\^", r"#", r"\$", r"=", r"@"):
            j = j.str.replace(pat, "", regex=True)
        j = j.str.replace(r"\s+", " ", regex=True).str.strip()
    df["judge"] = j
    return _roundtrip(df[df["judge"].str.strip() != ""])


def participant_string(df: pd.DataFrame) -> str:
    return " ".join(df.loc[df["speaker"] == "participant", "judge"].fillna("").astype(str))


def transcript_keys(filename: str, corrections: dict) -> dict | None:
    """record_id, redcap_event_name, room and recording date from a file name."""
    if filename in corrections["transcript_keys"]:
        return dict(corrections["transcript_keys"][filename])
    filename = corrections["transcript_read_as"].get(filename, filename)
    base = os.path.splitext(filename)[0]
    parts = base.split()
    if len(parts) < 6:
        warnings.warn(f"Unexpected transcript file name: {filename}")
        return None
    number, event, room, date = parts[0], parts[2], parts[3], parts[5]
    if "_" in number:
        num, suffix = number.split("_", 1)
        number = str(int(num))
        record_id = f"{number}_{suffix}"
    else:
        number = str(int(number))
        record_id = f"{number}_02"
    if base in corrections["transcript_cohort_suffix"]:
        record_id = f"{number}_0{corrections['transcript_cohort_suffix'][base]}"
    return {"record_id": record_id,
            "redcap_event_name": f"wave0{event[1]}_arm_1" if event.startswith("W")
            else "visit02_arm_1",
            "room": int(room.replace("R", "")),
            "date_ctpd": datetime.strptime(date, "%d%m%y").strftime("%Y-%m-%d")}


def one_per_visit(df: pd.DataFrame, visit_dates: pd.DataFrame) -> pd.DataFrame:
    """One transcript per visit: an identical copy is dropped; of two recordings of
    one visit, the one dated closest to the REDCap visit date is kept (then the
    earlier one, then by file name)."""
    order = list(df.index)
    dates = visit_dates.drop_duplicates(KEYS).set_index(KEYS)["info10_visitdate"]
    matched = pd.to_datetime(pd.Series(pd.MultiIndex.from_frame(df[KEYS]).map(dates),
                                       index=df.index), errors="coerce")
    gap = (pd.to_datetime(df["date_ctpd"], errors="coerce") - matched).abs().dt.days
    ranked = df.assign(_gap=gap.astype("Float64")).sort_values(
        ["_gap", "date_ctpd", "filename"], kind="mergesort", na_position="last")
    ranked = ranked[~ranked.duplicated(subset=["record_id", "participant_string"])]
    ranked = ranked[~ranked.duplicated(subset=KEYS)]
    if len(ranked) < len(df):
        print(f"  {len(df) - len(ranked)} duplicate recording(s) of a visit dropped")
    kept = set(ranked.index)
    return df.loc[[i for i in order if i in kept]].reset_index(drop=True)


def transcripts(corrections: dict, visit_dates: pd.DataFrame):
    """(normalized, unnormalized) transcript tables, one row per visit."""
    rows = {True: [], False: []}
    files = sorted(f for f in os.listdir(P.IRAP_JUDGED_TRANSCRIPTS_DIR) if f.endswith(".csv"))
    for name in files:
        if name in corrections["transcript_skip"]:
            continue
        df = pd.read_csv(Path(P.IRAP_JUDGED_TRANSCRIPTS_DIR) / name)
        name = corrections["transcript_renames"].get(name, name)
        keys = transcript_keys(name, corrections)
        if keys is None:
            continue
        df["judge"] = df["judge"].astype(str).str.strip()
        turns = segments(speaker_turns(df))
        for remove_marks in (True, False):
            text = participant_string(normalize(turns, remove_marks))
            rows[remove_marks].append({"filename": name, "participant_string": text, **keys})
    print(f"  {len(rows[True])} transcripts read")
    return tuple(one_per_visit(pd.DataFrame(rows[m]), visit_dates)[TRANSCRIPT_COLUMNS]
                 for m in (True, False))


# --------------------------------------------------------------------------- #
# Integration
# --------------------------------------------------------------------------- #
def nearest_visit_gap(people: pd.DataFrame, full: pd.DataFrame) -> pd.Series:
    """Years from the PET scan to the participant's nearest visit (visit - scan)."""
    scan = pd.to_datetime(people.set_index("record_id")["pet_date"], errors="coerce")
    visit_dates = pd.to_datetime(full["info10_visitdate"], errors="coerce")
    gaps = {}
    for pid, date in scan.items():
        mine = visit_dates[full["record_id"] == pid]
        if pd.isna(date) or mine.empty:
            gaps[pid] = np.nan
            continue
        diff = (mine - date).dt.total_seconds() / (365.25 * 24 * 3600)
        gaps[pid] = np.round(diff.loc[diff.abs().idxmin()], 2)
    return pd.Series(gaps)


def build(corrections: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables = load_tables(corrections)
    people = participants(tables, corrections)
    full, kept = visits(tables)
    full = full[full["record_id"].isin(people["record_id"])].copy()
    kept = kept[kept["record_id"].isin(people["record_id"])].copy()
    print(f"  {people['record_id'].nunique()} participants, {len(full)} visits")

    normalized, unnormalized = transcripts(corrections, kept)

    # Visit-level values from the participant table.
    by_id = people.set_index("record_id")
    for col in ["info04_sex", "is_native", "apoe_result", *PET_COLUMNS]:
        full[col] = full["record_id"].map(by_id[col])
    dob = pd.to_datetime(full["record_id"].map(by_id["info05_dob"]))
    full["info06_age"] = ((pd.to_datetime(full["info10_visitdate"]) - dob).dt.days
                          / 365.25).round(2)
    full = cognitive_scores(full)
    from_full = ["info04_sex", "info06_age", "is_native", *PET_COLUMNS, "apoe_result",
                 "episodic_z", "executive_z", "wm_z", "language_z", "overall_cognition_z",
                 *[f"{c}_z" for c in TEST_COLUMNS]]
    kept = kept.merge(full[KEYS + from_full], on=KEYS, how="left")

    # A visit with a transcript was recorded, whether or not REDCap says so.
    recorded = set(zip(normalized["record_id"], normalized["redcap_event_name"]))
    for df in (full, kept):
        has = df[KEYS].apply(tuple, axis=1).isin(recorded)
        df.loc[df["ctpd04_recorded"].isna() & has, "ctpd04_recorded"] = 1

    kept["pet_date"] = kept["record_id"].map(
        pd.to_datetime(by_id["pet_date"], errors="coerce"))
    kept["time_difference_any_visit_pet"] = kept["record_id"].map(nearest_visit_gap(people, full))
    kept = _roundtrip(kept)

    dataset = kept[kept["ctpd04_recorded"] == 1].merge(
        one_per_visit(normalized, kept), on=KEYS, how="inner")
    if dataset.duplicated(KEYS).any():
        raise SystemExit("two transcripts on one visit")
    return dataset[DATASET_COLUMNS], unnormalized


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", type=Path, default=None,
                    help="Write both files here instead of P.IRAP_DATASET / P.IRAP_TRANSCRIPTS.")
    args = ap.parse_args()
    dataset_path, transcripts_path = Path(P.IRAP_DATASET), Path(P.IRAP_TRANSCRIPTS)
    if args.out_dir:
        dataset_path = args.out_dir / dataset_path.name
        transcripts_path = args.out_dir / transcripts_path.name

    corrections = json.loads(Path(P.IRAP_CORRECTIONS).read_text(encoding="utf-8"))
    dataset, raw_transcripts = build(corrections)
    for path, df in ((dataset_path, dataset), (transcripts_path, raw_transcripts)):
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"Wrote {len(df)} rows to {path}")


if __name__ == "__main__":
    main()
