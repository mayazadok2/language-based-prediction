"""Tables 2 and 4 and the supplementary tables of the same shape (ST3, ST5,
ST8, ST13-16, and the numbers behind Figure 2): one row per task, one column per
model or rule, the mean of a positive-class measure over the MCCV splits with
its 95% t interval, and paired t-tests of each task's best column against the
others (Benjamini-Hochberg q within the task).

Columns: Class-size prior (positive with the joined sample's positive share),
Cog, Emb, Top-down, and Any positive (positive when any of the three models
is). The AUCs rank each model by its probability, Any positive by the maximum
of the three, and Class-size prior by its own 0/1 draws.

Table 5's one column, the demographics-only L1 logistic regression, is scored on
the same joined sample as Table 4 (its run covers every row the models scored).
"""
from dataclasses import dataclass

import pandas as pd

from src.labels import COG_SHORT, EMB_SHORT, TOP_DOWN_SHORT
from src.outputs import sources
from src.outputs import stats as st

RANDOM, ANY = "Class-size prior", "Any positive"
DEMOGRAPHICS = "Demographics-Based Logistic Regression"
MODELS = (COG_SHORT, EMB_SHORT, TOP_DOWN_SHORT)
METRIC_NAMES = {"f1": "F1", "precision": "Precision", "recall": "Recall",
                "auc_roc": "ROC-AUC", "auc_pr": "PR-AUC"}


@dataclass(frozen=True)
class Models:
    """Where one cohort's three models are read from: (run, phase) each."""
    cog: tuple[str, str]
    emb: tuple[str, str]
    top_down: tuple[str, str]


def main_models(cohort: str) -> Models:
    return Models((f"main_{cohort}", "cognitive"), (f"main_{cohort}", "embedding"),
                  (f"top_down_{cohort}", "top_down"))


def harmonized_models(cohort: str) -> Models:
    return Models((f"harmonized_cognition_{cohort}", "cognitive"),
                  (f"main_{cohort}", "embedding"), (f"top_down_{cohort}", "top_down"))


def visual_amyloid_models() -> Models:
    return Models(("visual_amyloid_wrap", "cognitive"), ("visual_amyloid_wrap", "embedding"),
                  ("visual_amyloid_top_down_wrap", "top_down"))


def regional_models(cohort: str) -> Models:
    return Models((f"regional_{cohort}", "cognitive"), (f"regional_{cohort}", "embedding"),
                  (f"regional_top_down_{cohort}", "top_down"))


def model_frames(models: Models, task: str) -> list[pd.DataFrame]:
    """The task's predictions of Cog, Emb and Top-down, in that order."""
    return [sources.predictions(run, phase, task)
            for run, phase in (models.cog, models.emb, models.top_down)]


def task_scores(cohort: str, task: str, models: Models, columns: tuple, metric: str) -> dict:
    """{column: per-split scores} on the joined sample."""
    frames = model_frames(models, task)
    if DEMOGRAPHICS in columns:
        frames.append(sources.predictions(f"demographics_{cohort}", "demographics", task))
    merged = st.join_predictions(frames)
    preds = dict(zip(MODELS, ("pred_0", "pred_1", "pred_2")))
    probs = dict(zip(MODELS, ("prob_0", "prob_1", "prob_2")))
    merged["pred_any"] = (merged[list(preds.values())].astype(int) == 1).any(axis=1).astype(int)
    merged["prob_any"] = merged[list(probs.values())].max(axis=1)
    merged["pred_random"] = st.random_prior(merged, cohort, task)
    merged["prob_random"] = merged["pred_random"].astype(float)
    preds.update({ANY: "pred_any", RANDOM: "pred_random", DEMOGRAPHICS: "pred_3"})
    probs.update({ANY: "prob_any", RANDOM: "prob_random", DEMOGRAPHICS: "prob_3"})
    out = {}
    for col in columns:
        if metric.startswith("auc"):
            out[col] = st.auc_scores(merged["fold_id"], merged["y_true"], merged[probs[col]], metric)
        else:
            out[col] = st.class_scores(merged["fold_id"], merged["y_true"], merged[preds[col]],
                                       metric)
    return out


def score_table(cohort: str, tasks: list[tuple[str, str]], models: Models, columns: tuple,
                metric: str = "f1") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(metrics, tests) over *tasks* [(label, task)]: one metrics row per task
    (mean, CI low, CI high per column, and the splits), one tests row per
    comparison of the task's best column with another."""
    rows, tests = [], []
    name = METRIC_NAMES[metric]
    for label, task in tasks:
        splits = task_scores(cohort, task, models, columns, metric)
        row = {"Cohort": cohort.upper(), "Task": label, "task": task}
        means = {}
        for col in columns:
            mean, lo, hi = st.mean_ci(splits[col])
            means[col] = mean
            row.update({f"{col} {name}": mean, f"{col} {name} CI low": lo,
                        f"{col} {name} CI high": hi})
        row["N splits"] = max(int(s.notna().sum()) for s in splits.values())
        rows.append(row)
        tests += [{"Cohort": cohort.upper(), "Task": label, "task": task, **t}
                  for t in st.best_vs_rest(splits, means)]
    return pd.DataFrame(rows), pd.DataFrame(tests)


def table(spec: list[tuple[str, list, Models]], columns: tuple,
          metric: str = "f1") -> tuple[pd.DataFrame, pd.DataFrame]:
    """score_table over several cohorts: *spec* is [(cohort, tasks, models)]."""
    parts = [score_table(c, tasks, m, columns, metric) for c, tasks, m in spec]
    return (pd.concat([p[0] for p in parts], ignore_index=True),
            pd.concat([p[1] for p in parts], ignore_index=True))
