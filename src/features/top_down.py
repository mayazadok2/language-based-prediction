"""The top-down model's features, one table per cohort.

    python -m src.features.top_down [--cohort irap wrap] [--out_dir DIR]

Writes ``P.TOP_DOWN_FEATURES[cohort]`` (or ``<cohort>_top_down_features.csv`` in
DIR): one row per transcript of the cohort's dataset, keyed IRAP ``record_id,
redcap_event_name`` and WRAP ``record_id, VisNo`` (``record_id`` is WRAP's
participant), with 13 features:

- disfluencies: ``filled_pauses``, ``false_starts``, ``repetitions``;
- lexical measures: ``TTR``, ``open_closed_ratio``, ``pronoun_noun_ratio``,
  ``mean_zipf`` (both from ``src.features.text_features``);
- yes/no annotations (``src.features.annotate``): ``short_sentences``,
  ``tom_mother``, ``tom_boy``, ``tom_girl``, ``criticise_characters``;
- ``correct_ciu``: IRAP, the number of the 23 content information units the
  annotation found (NA unless all 23 were answered); WRAP, the number the
  transcribers coded (``text_features``).

Six annotated variables are not features: ``probable_speculation``, ``empathy``,
``lightheartedness``, ``sad_depressed_despaired`` and ``irritability`` were
answered "yes" for fewer than 10% or more than 90% of transcripts, and
``improbable_interpretation`` did not agree with the human annotators in the
alternative annotator test.

Rows outside the annotated population have NA annotations; the model drops rows
missing any feature.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.features.ciu_items import CIU_COLUMNS
from src.features.text_features import FEATURES as TEXT_FEATURES, OUTPUT_NAME
from src.paths import P

COHORTS = ("irap", "wrap")
KEYS = {"irap": ["record_id", "redcap_event_name"], "wrap": ["record_id", "VisNo"]}
ANNOTATION_FEATURES = ["short_sentences", "tom_mother", "tom_boy", "tom_girl",
                       "criticise_characters"]
FEATURES = TEXT_FEATURES + ANNOTATION_FEATURES + ["correct_ciu"]


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"record_id": str, "participant_id": str},
                     encoding="utf-8-sig").rename(columns={"participant_id": "record_id"})
    if "VisNo" in df.columns:
        df["VisNo"] = pd.to_numeric(df["VisNo"], errors="coerce").astype("Int64")
    return df


def build(cohort: str, text_dir: Path, annotations_dir: Path) -> pd.DataFrame:
    keys = KEYS[cohort]
    df = _read(text_dir / OUTPUT_NAME.format(cohort=cohort))
    ann = _read(annotations_dir / cohort / f"{cohort}_annotations.csv")
    df = df.merge(ann[keys + ANNOTATION_FEATURES], on=keys, how="left", validate="many_to_one")
    if cohort == "irap":
        ciu = _read(annotations_dir / cohort / f"{cohort}_annotations_ciu.csv")
        complete = ciu[CIU_COLUMNS].notna().all(axis=1)
        ciu["correct_ciu"] = ciu[CIU_COLUMNS].sum(axis=1).where(complete)
        df = df.merge(ciu[keys + ["correct_ciu"]], on=keys, how="left", validate="many_to_one")
    out = df[keys + FEATURES]
    print(f"{cohort}: {len(out)} rows, {int(out[FEATURES].notna().all(axis=1).sum())} "
          "complete on all features")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", nargs="+", choices=COHORTS, default=list(COHORTS))
    ap.add_argument("--out_dir", type=Path, default=None,
                    help="default: data_paths.TOP_DOWN_FEATURES")
    args = ap.parse_args()
    for cohort in args.cohort:
        path = (args.out_dir / P.TOP_DOWN_FEATURES[cohort].name if args.out_dir
                else P.TOP_DOWN_FEATURES[cohort])
        path.parent.mkdir(parents=True, exist_ok=True)
        build(cohort, P.TEXT_FEATURES_DIR, P.ANNOTATIONS_DIR).to_csv(path, index=False)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
