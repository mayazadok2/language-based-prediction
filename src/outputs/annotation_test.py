"""Supplementary Table 11: the Alternative Annotator Test (Calderon, Reichart &
Dror 2025) of the LLM's labels against three human annotators.

Instances are (transcript, feature) labels on the 20 annotated descriptions.
For each annotator j in turn, the LLM and j are each scored by their agreement
with the other two annotators; W^f = 1 where the LLM scores at least as well as
j, W^h = 1 where j scores at least as well as the LLM. H0_j: rho^f_j <= rho^h_j
- eps, tested one-sided on d = W^h - W^f (Wilcoxon signed-rank below 30
instances, else a t-test). The three p values are Benjamini-Yekutieli corrected
at q; the winning rate omega is the share rejected, and a feature passes at
omega >= 0.5. rho is the mean of rho^f_j over the three annotators.
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.outputs import sources
from src.paths import P

EPSILON = 0.1
FDR_Q = 0.05
MIN_T_TEST_N = 30
KEYS = {"irap": ["record_id", "redcap_event_name"], "wrap": ["record_id", "VisNo"]}
#: The yes/no features the annotators labelled, by category, with display names.
CATEGORIES = [
    ("Lexical and Syntactic Properties", [("short_sentences", "Short Sentences")]),
    ("Objective Content", "ciu"),
    ("Subjective Interpretation", [("tom_mother", "Theory of Mind Mother"),
                                   ("tom_boy", "Theory of Mind Boy"),
                                   ("tom_girl", "Theory of Mind Girl"),
                                   ("improbable_interpretation", "Improbable Interpretation")]),
    ("Human Experience", [("criticise_characters", "Criticize Characters")]),
]
PROMPTS = ["short_sentences", "tom_mother", "tom_boy", "tom_girl", "improbable_interpretation",
           "criticise_characters"]
#: The 23 content units (CIU items), in checklist order.
CIU_ITEMS = ["boy", "girl", "woman", "kitchen", "exterior area visible through the window",
             "cookie", "jar", "stool", "sink", "plate", "dishcloth", "water", "window",
             "cupboard", "dishes", "curtains", "boy taking or stealing", "boy or stool falling",
             "woman drying or washing dishes/plate", "water overflowing or spilling",
             "action performed by the girl", "woman unconcerned by the overflowing",
             "woman indifferent to children"]
CIU_COLUMNS = [item.replace("/", "_").replace(" ", "_") for item in CIU_ITEMS]
#: The feature that fails the test; it is withheld from the top-down model.
FAILED_FEATURE = "improbable_interpretation"
ANNOTATORS = [f"annotator_{i + 1}" for i in range(len(P.HUMAN_ANNOTATORS))]


def _read(path) -> pd.DataFrame:
    return pd.read_csv(sources._note(path), dtype={"record_id": str, "VisNo": str},
                       encoding="utf-8-sig")


def _long(df: pd.DataFrame, cohort: str, features: list[str], value: str) -> pd.DataFrame:
    keys = KEYS[cohort]
    out = df[keys + features].melt(id_vars=keys, var_name="feature", value_name=value)
    out["key"] = out[keys].astype(str).agg("|".join, axis=1)
    out["cohort"] = cohort
    return out.set_index(["cohort", "key", "feature"])[[value]]


def load_labels() -> pd.DataFrame:
    """One row per (cohort, transcript, feature); a column per annotator, and
    ``llm``."""
    frames = []
    ciu_files = {"irap": P.ANNOTATIONS_DIR / "irap" / "irap_annotations_ciu.csv",
                 "wrap": P.ANNOTATIONS_DIR / "wrap_ciu_subset" / "wrap_annotations_ciu.csv"}
    for cohort in ("irap", "wrap"):
        humans = pd.concat([
            _long(_read(P.HUMAN_ANNOTATIONS_DIR / cohort / name
                        / f"{cohort}_human_annotations_{name}.csv"),
                  cohort, PROMPTS + CIU_COLUMNS, alias)
            for name, alias in zip(P.HUMAN_ANNOTATORS, ANNOTATORS)], axis=1)
        llm = _read(P.ANNOTATIONS_DIR / cohort / f"{cohort}_annotations.csv")
        ciu = _read(ciu_files[cohort])
        ciu = ciu.rename(columns={c: c.removeprefix("ciu_") for c in ciu.columns})
        if list(ciu.columns[-len(CIU_COLUMNS):]) != CIU_COLUMNS:
            raise SystemExit(f"{cohort}: the CIU columns are not the 23 items in order")
        llm_long = pd.concat([_long(llm, cohort, PROMPTS, "llm"),
                              _long(ciu, cohort, CIU_COLUMNS, "llm")])
        frames.append(humans.join(llm_long, how="left"))
    labels = pd.concat(frames).apply(pd.to_numeric)
    if labels[ANNOTATORS].isna().any().any():
        raise SystemExit("a human label is missing")
    return labels


def fleiss_kappa(ratings: np.ndarray) -> float:
    """Fleiss' kappa for binary labels, one row per instance, one column per rater."""
    n = ratings.shape[1]
    counts = np.stack([n - ratings.sum(1), ratings.sum(1)], axis=1)
    p_bar = (((counts ** 2).sum(1) - n) / (n * (n - 1))).mean()
    p_e = ((counts.sum(0) / counts.sum()) ** 2).sum()
    return 1.0 if p_e == 1 else (p_bar - p_e) / (1 - p_e)


def _benjamini_yekutieli(p: np.ndarray, q: float) -> np.ndarray:
    m = len(p)
    order = np.argsort(p)
    thresholds = np.arange(1, m + 1) / m * q / sum(1 / k for k in range(1, m + 1))
    below = np.nonzero(p[order] <= thresholds)[0]
    rejected = np.zeros(m, dtype=bool)
    if len(below):
        rejected[order[:below.max() + 1]] = True
    return rejected


def alt_test(labels: pd.DataFrame) -> dict:
    """omega and rho over *labels*' rows that have an LLM label."""
    rows = labels.dropna(subset=["llm"])
    humans, llm, n = rows[ANNOTATORS].to_numpy(), rows["llm"].to_numpy(), len(rows)
    p_values, rho = [], []
    for j in range(len(ANNOTATORS)):
        others = np.delete(humans, j, axis=1)
        score_llm = (others == llm[:, None]).mean(1)
        score_h = (others == humans[:, [j]]).mean(1)
        w_f, w_h = (score_llm >= score_h).astype(float), (score_h >= score_llm).astype(float)
        d = w_h - w_f
        if n < MIN_T_TEST_N:
            p = stats.wilcoxon(d - EPSILON, alternative="less").pvalue
        elif d.std(ddof=1) == 0:
            p = float(d.mean() >= EPSILON)
        else:
            p = stats.ttest_1samp(d, EPSILON, alternative="less").pvalue
        p_values.append(p)
        rho.append(w_f.mean())
    rejected = _benjamini_yekutieli(np.array(p_values), FDR_Q)
    return {"n": n, "omega": float(rejected.mean()), "rho": float(np.mean(rho))}


def table() -> tuple[pd.DataFrame, float, int]:
    """(one row per feature, Fleiss' kappa over all human labels, the number of
    labels per annotator)."""
    labels = load_labels()
    feature = labels.index.get_level_values("feature")
    ciu_names = dict(zip(CIU_COLUMNS, CIU_ITEMS))
    rows = []
    for category, features in CATEGORIES:
        features = list(ciu_names.items()) if features == "ciu" else features
        for key, name in features:
            r = alt_test(labels[feature == key])
            rows.append({"Category": category, "key": key, "Feature": name, "n": r["n"],
                         "rho": r["rho"], "omega": r["omega"], "passed": r["omega"] >= 0.5})
    kappa = fleiss_kappa(labels[ANNOTATORS].to_numpy())
    return pd.DataFrame(rows), kappa, len(labels)
