"""The statistics behind every table: per-split scores over the MCCV splits, t
intervals on their mean, paired t-tests between columns, and Benjamini-Hochberg q.

A table's columns are scored on one joined sample: the rows (split, observation)
every model scored. Every score is computed per split and then averaged.
"""
import zlib

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

KEY = ["fold_id", "obs_id"]
STARS = ((0.001, "***"), (0.01, "**"), (0.05, "*"))
#: Seed of the Class-size prior column; each (cohort, task) adds its own hash.
RANDOM_SEED = 0


def join_predictions(frames: list[pd.DataFrame], keep_missing_prob: bool = False) -> pd.DataFrame:
    """*frames* (one task's predictions, one per model) joined on (split,
    observation): ``y_true`` from the first, ``pred_i``/``prob_i`` from frame i.
    Rows with a missing label or prediction are dropped, and with a missing
    probability too unless *keep_missing_prob*. Sorted by (split, observation),
    so the row order depends on the data alone."""
    merged = frames[0][KEY + ["y_true", "final_pred", "final_prob"]].rename(
        columns={"final_pred": "pred_0", "final_prob": "prob_0"})
    for i, f in enumerate(frames[1:], start=1):
        merged = merged.merge(f[KEY + ["final_pred", "final_prob"]].rename(
            columns={"final_pred": f"pred_{i}", "final_prob": f"prob_{i}"}), on=KEY)
    preds = [f"pred_{i}" for i in range(len(frames))]
    probs = [] if keep_missing_prob else [f"prob_{i}" for i in range(len(frames))]
    return (merged.dropna(subset=["y_true", *preds, *probs])
            .sort_values(KEY, kind="stable").reset_index(drop=True))


def random_prior(merged: pd.DataFrame, cohort: str, task: str) -> np.ndarray:
    """Class-size prior: each row of the joined sample positive with probability
    p, the positive share of its unique observations; one draw per (split,
    observation) row, seeded by the cohort and task."""
    p = merged.drop_duplicates("obs_id")["y_true"].astype(int).mean()
    rng = np.random.default_rng([RANDOM_SEED, zlib.crc32(f"{cohort}:{task}".encode())])
    return (rng.random(len(merged)) < p).astype(int)


def class_scores(fold: pd.Series, y: pd.Series, pred: pd.Series, metric: str) -> pd.Series:
    """Positive-class *metric* ("f1", "precision", "recall") per split, indexed
    by fold_id; 0 where it is undefined."""
    y, pred = y.astype(int).to_numpy(), pred.astype(int).to_numpy()
    counts = pd.DataFrame({"tp": (y == 1) & (pred == 1), "fp": (y == 0) & (pred == 1),
                           "fn": (y == 1) & (pred == 0)}).groupby(fold.to_numpy()).sum()
    tp, fp, fn = (counts[c].to_numpy(dtype=float) for c in ("tp", "fp", "fn"))
    num, den = {"f1": (2 * tp, 2 * tp + fp + fn), "precision": (tp, tp + fp),
                "recall": (tp, tp + fn)}[metric]
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
    return pd.Series(score, index=counts.index.astype(int))


def auc_scores(fold: pd.Series, y: pd.Series, score: pd.Series, metric: str) -> pd.Series:
    """ROC-AUC ("auc_roc") or PR-AUC ("auc_pr") per split, NaN where a split
    holds one class only."""
    fn = roc_auc_score if metric == "auc_roc" else average_precision_score
    out = {}
    frame = pd.DataFrame({"fold": fold.to_numpy(), "y": y.astype(int).to_numpy(),
                          "s": score.to_numpy(dtype=float)})
    for f, g in frame.groupby("fold"):
        out[int(f)] = (float(fn(g["y"], g["s"])) if g["y"].nunique() == 2 and g["s"].notna().all()
                       else np.nan)
    return pd.Series(out, dtype=float)


def mean_ci(scores: pd.Series) -> tuple[float, float, float]:
    """Mean of the per-split scores and its 95% t interval (NaN splits dropped)."""
    x = scores.dropna().to_numpy(dtype=float)
    if x.size == 0:
        return np.nan, np.nan, np.nan
    mean = float(np.mean(x))
    if x.size < 2:
        return mean, np.nan, np.nan
    half = stats.t.ppf(0.975, x.size - 1) * np.sqrt((1 / x.size) * x.var(ddof=1))
    return mean, float(x.mean() - half), float(x.mean() + half)


def paired_t(a: pd.Series, b: pd.Series) -> tuple[float, int, float]:
    """(t, df, two-sided p) of the paired t-test on the per-split difference
    a - b, aligned on fold_id. With no variance: p = 1 if the mean difference
    is 0, else p = 0 (t = +-inf)."""
    d = (a - b).dropna().to_numpy(dtype=float)
    j = d.size
    if j < 2:
        return np.nan, j - 1, 1.0
    mean, var = float(d.mean()), float(d.var(ddof=1))
    if var == 0:
        return (np.nan, j - 1, 1.0) if mean == 0 else (float(np.copysign(np.inf, mean)), j - 1, 0.0)
    t = mean / np.sqrt((1 / j) * var)
    return float(t), j - 1, float(2 * stats.t.sf(abs(t), j - 1))


def best_column(means: dict) -> str | None:
    """The column with the highest mean; a tie goes to the later column."""
    best = None
    for name, v in means.items():
        if pd.notna(v) and (best is None or v >= means[best]):
            best = name
    return best


def best_vs_rest(splits: dict, means: dict) -> list[dict]:
    """The best column against each other column (paired t-tests), with BH q
    over these tests: one family. *splits* maps column -> per-split scores."""
    best = best_column(means)
    if best is None:
        return []
    tests = []
    for other in splits:
        if other == best:
            continue
        t, df, p = paired_t(splits[best], splits[other])
        tests.append({"A": best, "B": other, "Mean A": means[best], "Mean B": means[other],
                      "t": t, "df": df, "p": p})
    q = stats.false_discovery_control([r["p"] for r in tests])
    for r, qi in zip(tests, q):
        r["q"] = float(qi)
    return tests


def stars(q: float) -> str:
    return next((mark for cut, mark in STARS if q < cut), "")


def split_percents(values, decimals: int = 1) -> list[float]:
    """Fractions summing to 1 as percentages with *decimals* places that sum to
    exactly 100, rounded by largest remainder."""
    unit = 10 ** decimals
    scaled = [v * 100 * unit for v in values]
    if not all(np.isfinite(v) for v in scaled):
        return []
    floors = [int(np.floor(v)) for v in scaled]
    short = max(0, min(len(floors), 100 * unit - sum(floors)))
    for idx in np.argsort([-(v - f) for v, f in zip(scaled, floors)])[:short]:
        floors[idx] += 1
    return [f / unit for f in floors]
