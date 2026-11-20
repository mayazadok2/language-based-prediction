"""Build the WRAP transcript table and datasets from the WRAP data freeze.

    python -m src.data.wrap [transcripts] [dataset] [regional] [--out_dir DIR]

With no step named, all three run in order; each later step reads the file the
step before it wrote. Outputs go to ``P.WRAP_TRANSCRIPTS``, ``P.WRAP_DATASET`` and
``P.WRAP_REGIONAL_DATASET``, or, with ``--out_dir``, under the same file names in DIR.

transcripts
    One row per ``.cha`` transcript in ``P.WRAP_TRANSCRIPTS_ZIP``, parsed with
    pylangacq. Participant and visit come from the participant's ``@ID`` header
    (``language|corpus|code|age|sex|group|SES|role|education|custom``: group is
    the participant, custom the visit), not from the file name. Columns:

    - ``raw_chat_text``: the participant's (``*PAR``) main tiers, untouched; the
      transcribers' codes, including the ``[+ N]`` CIU postcodes, are read from it.
    - ``clean_text``: the same tiers with the CHAT markup removed (codes, gestures,
      pauses, unintelligible and omitted words, form markers) and fillers,
      repetitions and false starts kept as spoken. This is the embedded text.
    - ``mor_words``: the surface word of every token of the ``%mor`` tier (the
      words CLAN counts). Where pylangacq cannot align an utterance with its
      ``%mor`` tier (an omitted-word entry such as ``0prep|at``), the utterance's
      ``clean_text`` words stand in.

dataset
    One row per transcript with text: demographics, APOE, both amyloid measures
    and the cognitive scores. Participant IDs are strings and keep their letter
    prefixes. Per visit:

    - ``info06_age`` = age at baseline + days since baseline / 365.25.
    - ``amyloid_pib`` (expert visual rating, 1 = positive) and ``pib_index`` (PiB
      DVR cortical composite) each come from the participant's scan nearest in
      time to the visit, before or after, matched separately since the two scan
      sets differ. ``*_gap_days`` is the absolute gap, ``*_visit_minus_scan_years``
      the signed one. A value whose scan is more than ``--max_gap_years`` (8) from
      the visit is blanked. A DVR composite below 0.1 is a failed reconstruction
      and is treated as missing.
    - ``apoe_result``: carrier of at least one e4 allele.
    - The 13 tests under the names the IRAP dataset uses, their z-scores over
      these rows and the domain scores (``src.data.cognition``); WRAP's four
      composites, and its 10 test z-scores against WRAP's reference mean and sd
      (timed test sign-flipped).

regional
    The dataset plus the PiB DVR of four cortical regions, ``pib_dvr_<region>``,
    each the volume-weighted mean over its AAL regions, both hemispheres, of the
    scan ``pib_index`` was matched to; blank wherever ``pib_index`` is blank.
"""
from __future__ import annotations

import argparse
import re
import tempfile
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.cognition import (DOMAIN_SCORE_COLUMNS, TEST_COLUMNS, WRAP_COMPOSITE_Z_COLS,
                                WRAP_RAW_TEST_COLS, WRAP_RAW_TEST_Z_COLS, cognitive_scores)
from src.paths import P

STEPS = ("transcripts", "dataset", "regional")
DAYS_PER_YEAR = 365.25
PARTICIPANT = "PAR"
ID_CODE, ID_GROUP, ID_CUSTOM = 2, 5, 9   # @ID fields: role code, participant, visit

#: A DVR composite below this is a failed reconstruction, not a low burden.
PIB_INDEX_MIN_VALID = 0.1

#: WRAP neuropsychological column -> the name the IRAP dataset uses for the same test.
COGNITIVE_RAW_MAP = {
    "tTotal": "ravlt_total_learning_sum_1_to_5",
    "drraw": "ravlt_raw_score_t8",
    "recraw": "ravlt_raw_score_t9",
    "trla": "tmt_a_time",
    "trlb": "tmt_b_time",
    "iqbdr": "block_design_total_raw_score",
    "waisrTot": "dsst_total_raw_score_2_min",
    "iqdspf": "digit_span_for_total_raw_score",
    "iqlnsr": "number_letter_total_raw_score",
    "iqsimr": "similarities_total_raw_score",
    "iqvocr": "vocabulary_total_raw_score",
    "flutot": "verbal_fluency_phonemic_avg_raw_score",
    "animTotRaw": "verbal_fluency_animals_raw_total",
}
assert sorted(COGNITIVE_RAW_MAP.values()) == sorted(TEST_COLUMNS)

#: WRAP raw test -> its (mean, sd) columns in the reference-coefficient file.
REFERENCE_COLUMNS = {
    "ttotal": ("mu_tTotal_CU", "sigma_tTotal_CU"),
    "wmsrtot": ("mu_wmsrTot_CU", "sigma_wmsrTot_CU"),
    "bvmttot": ("mu_bvmttot_CU", "sigma_bvmttot_CU"),
    "drraw": ("mu_drraw_CU", "sigma_drraw_CU"),
    "wmsrtot2": ("mu_wmsrTot2_CU", "sigma_wmsrTot2_CU"),
    "bvmtdel": ("mu_bvmtdel_CU", "sigma_bvmtdel_CU"),
    "trlb": ("mu_trlb_CU", "sigma_trlb_CU"),
    "flucfl": ("mu_flucfl_CU", "sigma_flucfl_CU"),
    "waisrtot": ("mu_waisrTot_CU", "sigma_waisrTot_CU"),
    "mmsetot": ("mu_mmseTot_CU", "sigma_mmseTot_CU"),
}
REVERSED_RAW_TESTS = {"trlb"}

#: Each region -> its AAL regions (each taken left and right).
AAL_REGIONS = {
    "cingulate": ["cingulum_ant", "cingulum_mid", "cingulum_post"],
    "frontal": ["frontal_sup", "frontal_mid", "frontal_inf_oper", "frontal_inf_tri",
                "frontal_sup_medial", "frontal_sup_orb", "frontal_mid_orb", "frontal_inf_orb",
                "frontal_med_orb", "rectus"],
    "parietal": ["parietal_sup", "parietal_inf", "angular", "supramarginal", "precuneus"],
    "temporal": ["temporal_sup", "temporal_mid", "temporal_inf"],
}
REGION_COLUMNS = [f"pib_dvr_{r}" for r in AAL_REGIONS]

TRANSCRIPT_COLUMNS = ["filename", "participant_id", "wrap_visit", "clean_text",
                      "raw_chat_text", "mor_words"]
DATASET_COLUMNS = [
    "participant_id", "VisNo", "clean_text",
    "apoe_result",
    "amyloid_pib", "amyloid_pib_gap_days", "pib_visit_minus_scan_years",
    "pib_index", "pib_index_gap_days", "pib_index_visit_minus_scan_years",
    "info04_sex", "info06_age", "occup01_edu",
    *TEST_COLUMNS, *[f"{c}_z" for c in TEST_COLUMNS], *DOMAIN_SCORE_COLUMNS,
    *WRAP_COMPOSITE_Z_COLS, *WRAP_RAW_TEST_Z_COLS,
]


# --------------------------------------------------------------------------- #
# Transcripts
# --------------------------------------------------------------------------- #
def light_clean(text: str) -> str:
    """One CHAT main tier without its markup; fillers, repetitions and false starts kept."""
    t = text
    t = re.sub(r"\[[^\]]*\]", " ", t)        # [..] codes, replacements, postcodes
    t = re.sub(r"&=\S+", " ", t)             # &=laughs: non-verbal actions
    t = re.sub(r"&[-+]?", "", t)             # &-um, &uh: keep the word
    t = re.sub(r"\(\s*[.\d]+\s*\)", " ", t)  # (.) (...) (2.5): pauses
    t = re.sub(r"[()]", "", t)               # (be)cause -> because
    t = re.sub(r"\b0\S*", " ", t)            # 0word: omitted words
    t = re.sub(r"\b[xyw]{3}\b", " ", t)      # xxx yyy www: unintelligible
    t = re.sub(r"@\S*", "", t)               # @s @x: form markers
    t = re.sub(r"(?<!\w)\+\S*", ".", t)      # +/. +... +" ...: terminators and linkers
    t = t.replace("+", " ").replace("~", " ")  # compounds and clitics
    t = re.sub(r'[<>^#$="]', " ", t)
    t = re.sub(r"\s+([.?!,;])", r"\1", t)
    t = re.sub(r"(?:\.\s*){2,}", ". ", t)
    return re.sub(r"\s+", " ", t).strip()


def participant_and_visit(cha_path: Path) -> tuple[str | None, str | None]:
    """(participant, visit) from the participant's ``@ID`` header line."""
    for line in cha_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("@ID:"):
            fields = line.split("\t", 1)[-1].split("|")
            if len(fields) > ID_CUSTOM and fields[ID_CODE] == PARTICIPANT:
                return fields[ID_GROUP].strip() or None, fields[ID_CUSTOM].strip() or None
    return None, None


def build_transcripts() -> pd.DataFrame:
    import pylangacq

    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(P.WRAP_TRANSCRIPTS_ZIP) as zf:
            for name in zf.namelist():
                if (name.endswith(".cha") and "__MACOSX" not in name
                        and not Path(name).name.startswith("._")):
                    zf.extract(name, tmp)
        cha_dir = next(Path(tmp).rglob("*.cha")).parent
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # %mor alignment warnings on omitted words
            reader = pylangacq.read_chat(str(cha_dir), strict=False)
        rows = []
        for path, utterances in zip(reader.file_paths, reader.utterances(by_file=True)):
            path = Path(path)
            participant_id, wrap_visit = participant_and_visit(path)
            raw, clean, words = [], [], []
            for utt in utterances:
                if utt.participant != PARTICIPANT:
                    continue
                tier = utt.tiers.get(PARTICIPANT, "")
                if tier.strip():
                    raw.append(tier.strip())
                line = light_clean(tier)
                if line:
                    clean.append(line)
                if utt.tokens:
                    words += [tok.word for tok in utt.tokens if tok.pos and tok.word]
                elif utt.tiers.get("%mor") and line:
                    words += line.split()
            rows.append({"filename": path.name, "participant_id": participant_id,
                         "wrap_visit": wrap_visit, "clean_text": " ".join(clean),
                         "raw_chat_text": " ".join(raw), "mor_words": " ".join(words)})
    df = pd.DataFrame(rows, columns=TRANSCRIPT_COLUMNS)
    return df.sort_values(["participant_id", "wrap_visit", "filename"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def pid(s: pd.Series) -> pd.Series:
    """``sub-wrap<ID>`` -> ``<ID>``: only the shared prefix is removed."""
    return s.astype(str).str.replace("sub-wrap", "", regex=False)


def _per_visit(path: Path, columns: list[str]) -> pd.DataFrame:
    """``columns`` of a freeze file keyed (participant_id, VisNo), numeric, one row per key."""
    d = pd.read_csv(path, dtype=str)
    d["participant_id"] = d["WRAPNo"].astype(str)
    d["VisNo"] = pd.to_numeric(d["VisNo"], errors="coerce").astype("Int64")
    for col in columns:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d[["participant_id", "VisNo", *columns]].dropna(subset=["VisNo"])
    return d.drop_duplicates(subset=["participant_id", "VisNo"]).reset_index(drop=True)


def load_apoe() -> pd.DataFrame:
    p = (pd.concat([pd.read_csv(f, sep="\t") for f in P.WRAP_PET_PARTICIPANTS])
         .drop_duplicates(subset="subject_id").reset_index(drop=True))
    both = p["apoe_e1"].notna() & p["apoe_e2"].notna()
    e4 = (p["apoe_e1"] == 4).astype(int) + (p["apoe_e2"] == 4).astype(int)
    apoe = (e4 > 0).astype("Int64")
    apoe[~both] = pd.NA
    out = pd.DataFrame({"participant_id": pid(p["subject_id"]), "apoe_result": apoe,
                        "ed_years_pet": p["ed_years"]})
    return out.drop_duplicates(subset="participant_id").reset_index(drop=True)


def load_demographics() -> pd.DataFrame:
    """Sex (1 male, 2 female) and years of education per participant."""
    d = pd.read_csv(P.WRAP_DEMOGRAPHICS, dtype=str)
    sex = pd.to_numeric(d["gender"], errors="coerce")
    edu = pd.to_numeric(d["EducYrs"], errors="coerce").fillna(
        pd.to_numeric(d["OC_Reporting_EducYears"], errors="coerce"))
    out = pd.DataFrame({"participant_id": d["WRAPNo"].astype(str),
                        "info04_sex": sex.where(sex.isin([1, 2])), "occup01_edu": edu})
    return out.drop_duplicates(subset="participant_id").reset_index(drop=True)


def load_visit_times() -> pd.DataFrame:
    fq = _per_visit(P.WRAP_VISIT_TIMES, ["Days_Since_Baseline", "Age_At_Baseline_Int"])
    fq = fq.rename(columns={"Days_Since_Baseline": "visit_days",
                            "Age_At_Baseline_Int": "age_baseline"})
    return fq.dropna(subset=["visit_days"]).reset_index(drop=True)


def load_visual_scans() -> pd.DataFrame:
    vr = pd.read_csv(P.WRAP_PIB_VISUAL_RATINGS, sep="\t")
    out = pd.DataFrame({"participant_id": pid(vr["subject_id"]),
                        "scan_days": pd.to_numeric(vr["days_since_baseline"], errors="coerce"),
                        "amyloid_pib": (vr["rating"] == "Positive").astype("Int64")})
    return out.dropna(subset=["scan_days"]).reset_index(drop=True)


def load_dvr_scans() -> pd.DataFrame:
    """One row per PiB DVR scan: the composite and the four regional DVRs."""
    d = pd.read_csv(P.WRAP_PIB_DVR, sep="\t")
    d["participant_id"] = pid(d["subject_id"])
    d["scan_days"] = pd.to_numeric(d["days_since_baseline"], errors="coerce")
    d["pib_index"] = pd.to_numeric(d["pib_index"], errors="coerce")
    d = d.dropna(subset=["scan_days"]).drop_duplicates(subset=["participant_id", "scan_days"])
    failed = (d["pib_index"] < PIB_INDEX_MIN_VALID).to_numpy()
    out = d[["participant_id", "scan_days", "pib_index"]].copy()
    for region, aal in AAL_REGIONS.items():
        cols = [f"{r}_{h}" for r in aal for h in ("r", "l")]
        dvr = d[[f"dvr_{c}" for c in cols]].apply(pd.to_numeric, errors="coerce").to_numpy()
        vol = d[[f"volume_cc_{c}" for c in cols]].apply(pd.to_numeric, errors="coerce").to_numpy()
        out[f"pib_dvr_{region}"] = (dvr * vol).sum(axis=1) / vol.sum(axis=1)
    out.loc[failed, ["pib_index", *REGION_COLUMNS]] = np.nan
    return out.reset_index(drop=True)


def nearest_scan(visits: pd.DataFrame, scans: pd.DataFrame, value_cols: list[str],
                 gap_days_col: str, signed_years_col: str) -> pd.DataFrame:
    """Each visit's nearest-in-time scan of the participant, before or after."""
    left = visits.dropna(subset=["visit_days"]).sort_values("visit_days")
    merged = pd.merge_asof(left, scans.sort_values("scan_days"), left_on="visit_days",
                           right_on="scan_days", by="participant_id", direction="nearest")
    gap = merged["visit_days"] - merged["scan_days"]
    merged[gap_days_col] = gap.abs()
    merged[signed_years_col] = gap / DAYS_PER_YEAR
    keep = ["participant_id", "VisNo", *value_cols, gap_days_col, signed_years_col]
    return visits.merge(merged[keep], on=["participant_id", "VisNo"], how="left")


def wrap_test_zscores() -> pd.DataFrame:
    """WRAP's 10 tests as z-scores against its reference sample (timed test flipped)."""
    v = _per_visit(P.WRAP_CALC_VALUES, WRAP_RAW_TEST_COLS)
    ref = pd.read_csv(P.WRAP_COMPOSITE_COEFS).iloc[0]
    for col in WRAP_RAW_TEST_COLS:
        mu, sigma = REFERENCE_COLUMNS[col]
        z = (v[col] - ref[mu]) / ref[sigma]
        v[f"wrap_z_{col}"] = -z if col in REVERSED_RAW_TESTS else z
    return v[["participant_id", "VisNo", *WRAP_RAW_TEST_Z_COLS]]


def build_dataset(transcripts: pd.DataFrame, max_gap_years: float,
                  regional: bool = False) -> pd.DataFrame:
    t = transcripts.copy()
    t["participant_id"] = t["participant_id"].astype(str)
    t["VisNo"] = pd.to_numeric(t["wrap_visit"], errors="coerce").astype("Int64")
    t = t.merge(load_visit_times(), on=["participant_id", "VisNo"], how="left")
    t["info06_age"] = t["age_baseline"] + t["visit_days"] / DAYS_PER_YEAR

    t = nearest_scan(t, load_visual_scans(), ["amyloid_pib"],
                     "amyloid_pib_gap_days", "pib_visit_minus_scan_years")
    t = nearest_scan(t, load_dvr_scans(), ["pib_index", *REGION_COLUMNS],
                     "pib_index_gap_days", "pib_index_visit_minus_scan_years")
    for value_cols, gap_col in ((["amyloid_pib"], "amyloid_pib_gap_days"),
                                (["pib_index", *REGION_COLUMNS], "pib_index_gap_days")):
        t.loc[t[gap_col] > max_gap_years * DAYS_PER_YEAR, value_cols] = np.nan

    t = t.merge(load_apoe(), on="participant_id", how="left")
    t = t.merge(load_demographics(), on="participant_id", how="left")
    t["occup01_edu"] = t["occup01_edu"].fillna(pd.to_numeric(t["ed_years_pet"], errors="coerce"))

    t = t[t["clean_text"].notna() & (t["clean_text"].str.strip() != "")].copy()
    neuro = _per_visit(P.WRAP_NEUROPSYCH, list(COGNITIVE_RAW_MAP)).rename(columns=COGNITIVE_RAW_MAP)
    t = cognitive_scores(t.merge(neuro, on=["participant_id", "VisNo"], how="left"))
    t = t.merge(_per_visit(P.WRAP_COMPOSITE_SCORES, WRAP_COMPOSITE_Z_COLS),
                on=["participant_id", "VisNo"], how="left")
    t = t.merge(wrap_test_zscores(), on=["participant_id", "VisNo"], how="left")

    if regional:
        has = t["pib_index"].notna()
        if t.loc[has, REGION_COLUMNS].isna().any(axis=None):
            raise RuntimeError("a visit with a pib_index has no regional DVR")
        if t.loc[~has, REGION_COLUMNS].notna().any(axis=None):
            raise RuntimeError("a visit without a pib_index has a regional DVR")
    columns = DATASET_COLUMNS + (REGION_COLUMNS if regional else [])
    return t[columns].reset_index(drop=True)


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="*", metavar="STEP",
                    help=f"any of {', '.join(STEPS)}, run in that order (default: all)")
    ap.add_argument("--max_gap_years", type=float, default=8.0,
                    help="blank an amyloid value whose scan is further than this from the visit")
    ap.add_argument("--out_dir", type=Path, default=None,
                    help="write the outputs here, under their default file names")
    args = ap.parse_args()
    unknown = sorted(set(args.steps) - set(STEPS))
    if unknown:
        ap.error(f"unknown step(s) {unknown}; choose from {', '.join(STEPS)}")
    args.steps = args.steps or list(STEPS)

    out = {name: (args.out_dir / path.name if args.out_dir else path)
           for name, path in (("transcripts", P.WRAP_TRANSCRIPTS), ("dataset", P.WRAP_DATASET),
                              ("regional", P.WRAP_REGIONAL_DATASET))}
    for path in out.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    if "transcripts" in args.steps:
        t = build_transcripts()
        t.to_csv(out["transcripts"], index=False, encoding="utf-8-sig")
        print(f"wrote {out['transcripts']}: {len(t)} transcripts, "
              f"{t['participant_id'].nunique()} participants")
    for step in ("dataset", "regional"):
        if step in args.steps:
            t = pd.read_csv(out["transcripts"], dtype=str, encoding="utf-8-sig")
            df = build_dataset(t, args.max_gap_years, regional=step == "regional")
            df.to_csv(out[step], index=False)
            print(f"wrote {out[step]}: {len(df)} rows, {df['participant_id'].nunique()} "
                  f"participants; pib_index on {int(df['pib_index'].notna().sum())} rows")


if __name__ == "__main__":
    main()
