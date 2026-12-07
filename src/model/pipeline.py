"""Nested Monte Carlo cross-validation of the embedding, cognitive and top-down models.

For each task, the rows with a label are split ``--n_repeats`` times into 80/20
train/test sets, grouped by participant and stratified by label. Within each
split, on the training rows only:

1. Phase 1 screens every configuration with fixed HPs (``--alpha``,
   ``--lambda_b``, ``--lambda_s``) by 5-fold inner CV and keeps the best
   ``--top_k``. An embedding configuration is (model, reduction, dims, domain);
   a cognitive or top-down one is (feature set, domain).
2. Phase 2 tunes (alpha, lambda_b, lambda_s) for each kept configuration on the
   same inner folds.
3. The winner is refit on the whole training set and predicts the test rows.

Selection is on the positive class's F1. Each split is one job; its result is
cached under ``fold_cache/`` so an interrupted run resumes where it stopped.

``--phase demographics`` is the demographics-only reference of Table 5: on the
same rows and splits, an L1 logistic regression (C = 1, no tuning) on age, sex
and years of education, standardized within each training set.

Usage::

    python -m src.model.pipeline --cohort irap --run main_irap
    python -m src.model.pipeline --cohort wrap --run top_down_wrap --phase top_down
    python -m src.model.pipeline --cohort irap --run demographics_irap --phase demographics
"""
import os

# Many single-threaded workers: the HMDR fits are small float64 problems.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src import labels  # noqa: E402
from src.model import engine  # noqa: E402
from src.model.embeddings import ALL_MODELS, MODELS, EmbeddingFactory  # noqa: E402
from src.model.reduction import METHODS, reduce_train_test  # noqa: E402
from src.paths import P  # noqa: E402

logger = logging.getLogger("pipeline")

#: Per-cohort wiring. ``dims`` mirror the sizes of the cohort's cognitive
#: feature sets, so the two models are compared at matching dimensionality.
COHORTS = {
    "irap": {
        "dataset": "IRAP_DATASET",
        "text_col": "participant_string",
        "group_col": "record_id",
        "domains": engine.DOMAIN_CONTEXTS,
        "dims": [1, 4, 13],
        # Key columns of the top-down table (in it, and in the dataset).
        "feature_keys": ["record_id", "redcap_event_name"],
        "dataset_keys": ["record_id", "redcap_event_name"],
    },
    "wrap": {
        "dataset": "WRAP_DATASET",
        "text_col": "clean_text",
        "group_col": "participant_id",
        # WRAP records no native language.
        "domains": engine.DOMAIN_CONTEXTS[:4],
        "dims": [1, 3, 10],
        "feature_keys": ["record_id", "VisNo"],
        "dataset_keys": ["participant_id", "VisNo"],
    },
}

PREDICTION_COLUMNS = labels.PREDICTION_COLUMNS
INNER_FOLDS = 5
INNER_SEED = 42

#: Data shared with the worker processes. Set before the pool forks, so the
#: children inherit it instead of receiving a pickled copy per job.
_SHARED: dict = {}


# --- Small helpers ------------------------------------------------------------------
def _json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"{type(obj).__name__} is not JSON serializable")


def _dump_json_atomic(obj, path):
    """Write *obj* whole or not at all (temp file, then rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w") as f:
            json.dump(obj, f, default=_json_default)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _load_json(path, default):
    try:
        with Path(path).open() as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _selection_f1(y_true, y_pred):
    """The selection metric: F1 of the positive class."""
    return f1_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0)


# --- Splits ---------------------------------------------------------------------------
def _stratified_group_shuffle_splits(y, groups, n_repeats, test_size, seed):
    """Monte Carlo CV splits, grouped by participant and stratified by label.

    Split i draws from ``SeedSequence(seed).spawn(n_repeats)[i]``, so it is the
    same for any n_repeats > i. Each participant's label is that of its first row.
    """
    uniq_groups, first_idx = np.unique(groups, return_index=True)
    group_label = y[first_idx].astype(int)
    rows_by_group = [np.where(groups == g)[0] for g in uniq_groups]

    splits = []
    for ss in np.random.SeedSequence(seed).spawn(n_repeats):
        rng = np.random.default_rng(ss)
        test_group_pos = []
        for cls in np.unique(group_label):
            cls_pos = np.where(group_label == cls)[0]
            n_test = int(round(len(cls_pos) * test_size))
            # A non-empty, non-exhaustive draw from each class.
            n_test = min(max(n_test, 1), len(cls_pos) - 1) if len(cls_pos) > 1 else 0
            if n_test:
                test_group_pos.extend(rng.choice(cls_pos, size=n_test, replace=False))
        test_mask = np.zeros(len(uniq_groups), dtype=bool)
        test_mask[np.array(test_group_pos, dtype=int)] = True
        test_idx = np.concatenate([rows_by_group[g] for g in np.where(test_mask)[0]])
        train_idx = np.concatenate([rows_by_group[g] for g in np.where(~test_mask)[0]])
        splits.append((np.sort(train_idx), np.sort(test_idx)))
    return splits


def _inner_cv_splits(df, y, group_col):
    """Inner folds grouped by participant and stratified by label.

    Plain stratified folds only when grouping cannot place every class in
    every fold.
    """
    y = np.asarray(y)
    groups = df[group_col].to_numpy()
    feasible = len(np.unique(groups)) >= INNER_FOLDS and all(
        len(np.unique(groups[y == c])) >= INNER_FOLDS for c in np.unique(y))
    if feasible:
        return list(StratifiedGroupKFold(n_splits=INNER_FOLDS, shuffle=True,
                                         random_state=INNER_SEED).split(df, y, groups))
    return list(StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True,
                                random_state=INNER_SEED).split(df, y))


# --- Phase 2 (shared by both workers) ---------------------------------------------------
def _tune_hps(train_df, feat_cols, domain_col, inner_splits, fixed_hp):
    """Phase 2: the best (alpha, lambda_b, lambda_s) by mean inner-CV F1.

    Ties go to the higher mean confidence of the correct inner predictions,
    then to the earlier grid point. Returns (hp, score) or (None, -inf).
    """
    best_score, best_conf, best_hp = -np.inf, -np.inf, None
    for alpha, lb, ls in engine.hp_candidates(fixed_hp):
        scores, correct_confs = [], []
        for tr, vl in inner_splits:
            res = engine.fit_and_eval(train_df.iloc[tr].copy(), train_df.iloc[vl].copy(),
                                      feat_cols, domain_col, "_target", alpha, lb, ls)
            if res is None or len(np.unique(res["y_true"])) < 2:
                continue
            try:
                scores.append(_selection_f1(res["y_true"], res["y_pred"]))
            except Exception:
                pass
            yt, yp, yb = (np.array(res[k]) for k in ("y_true", "y_pred", "y_prob"))
            correct = yt == yp
            if correct.any():
                correct_confs.extend(
                    np.where(yt[correct] == 1, yb[correct], 1 - yb[correct]).tolist())
        if scores:
            mean_score = float(np.mean(scores))
            mean_conf = float(np.mean(correct_confs)) if correct_confs else 0.0
            if mean_score > best_score or (mean_score == best_score and mean_conf > best_conf):
                best_score, best_conf, best_hp = mean_score, mean_conf, (alpha, lb, ls)
    return best_hp, best_score


def _p2_checkpoint(path):
    """Phase-2 entries that can rebuild their predictions (held-out ids and score)."""
    return [e for e in _load_json(path, []) if "ids" in e and "best_score" in e]


def _prediction_rows(fold_id, winner, config, test_df, group_col, meta_cols):
    """One predictions-file row per held-out observation of the winning configuration."""
    obs_to_pid = dict(zip(test_df["_obs_id"], test_df[group_col]))
    obs_to_meta = {c: dict(zip(test_df["_obs_id"], test_df[c])) for c in meta_cols}
    rows = []
    for oid, yt, yp, pp in zip(winner["ids"], winner["y_true"], winner["y_pred"],
                               winner["y_prob"]):
        row = {"fold_id": fold_id, "record_id": obs_to_pid.get(oid, oid), "obs_id": oid,
               "y_true": float(yt), "final_pred": float(yp), "final_prob": float(pp),
               "final_config": config}
        for c, m in obs_to_meta.items():
            val = m.get(oid)
            row[c] = None if val is None or (isinstance(val, float) and np.isnan(val)) else val
        rows.append(row)
    return rows


def _fold_frames(job):
    df = _SHARED["df"]
    return (df.iloc[job["train_idx"]].reset_index(drop=True),
            df.iloc[job["test_idx"]].reset_index(drop=True))


# --- Workers (module level, so the process pool can run them) ----------------------------
def _outer_fold_embedding_worker(job):
    """One outer split of the embedding model. Returns its prediction rows, or None."""
    emb_dict = _SHARED["embeddings"]
    methods, dims, domains = _SHARED["methods"], _SHARED["dims"], _SHARED["domains"]
    group_col, top_k, fixed_hp = _SHARED["group_col"], _SHARED["top_k"], _SHARED["fixed_hp"]
    gap_col = _SHARED["gap_feature_col"]
    fold_id, train_idx, test_idx = job["fold_id"], job["train_idx"], job["test_idx"]
    p1_path, p2_path = Path(job["p1_path"]), Path(job["p2_path"])

    def _with_gap(cols):
        return cols + [gap_col] if gap_col else cols

    train_df, test_df = _fold_frames(job)
    y_train = train_df["_target"].values.astype(int)
    if len(np.unique(y_train)) < 2 or len(y_train) < 5:
        return None
    inner_splits = _inner_cv_splits(train_df, y_train, group_col)

    # Phase 1: every (model, method, dims, domain) at the fixed HPs. Each
    # reduction is fit once per inner fold and shared by all domains.
    p1_done = _load_json(p1_path, [])
    config_scores = {(e["model"], e["method"], e["n_dims"], e["domain"]): e["score"]
                     for e in p1_done}
    for model_name, all_emb in emb_dict.items():
        train_emb = all_emb[np.array(train_idx)]
        for method in methods:
            for n_dims in dims:
                feat_cols = [f"red_{i}" for i in range(n_dims)]
                pending = [d for d in domains if (model_name, method, n_dims, d) not in config_scores]
                if not pending:
                    continue
                reduced = []
                for tr, vl in inner_splits:
                    try:
                        X_tr, X_vl = reduce_train_test(train_emb[tr], train_emb[vl], method, n_dims)
                    except Exception:
                        continue
                    reduced.append((tr, vl, X_tr, X_vl))
                for domain_col in pending:
                    scores = []
                    for tr, vl, X_tr, X_vl in reduced:
                        tr_fold = train_df.iloc[tr].copy().reset_index(drop=True)
                        vl_fold = train_df.iloc[vl].copy().reset_index(drop=True)
                        tr_fold[feat_cols] = X_tr
                        vl_fold[feat_cols] = X_vl
                        res = engine.fit_and_eval(tr_fold, vl_fold, _with_gap(feat_cols),
                                                  domain_col, "_target", *fixed_hp)
                        if res is None or len(np.unique(res["y_true"])) < 2:
                            continue
                        scores.append(_selection_f1(res["y_true"], res["y_pred"]))
                    if scores:
                        key = (model_name, method, n_dims, domain_col)
                        config_scores[key] = float(np.mean(scores))
                        p1_done.append({"model": model_name, "method": method, "n_dims": n_dims,
                                        "domain": domain_col, "score": config_scores[key]})
                        _dump_json_atomic(p1_done, p1_path)
    if not config_scores:
        return None

    # Stable sort: ties keep the screening order.
    top = sorted(config_scores, key=lambda k: config_scores[k], reverse=True)
    if top_k > 0:
        top = top[:top_k]

    # Phase 2 for the kept configurations, then the held-out prediction.
    p2_done = _p2_checkpoint(p2_path)
    done = {(e["model"], e["method"], e["n_dims"], e["domain"]): e for e in p2_done}
    results = [done[k] for k in top if k in done]
    reductions = {}
    for model_name, method, n_dims, domain_col in top:
        if (model_name, method, n_dims, domain_col) in done:
            continue
        if (model_name, method, n_dims) not in reductions:
            try:
                reductions[(model_name, method, n_dims)] = reduce_train_test(
                    emb_dict[model_name][np.array(train_idx)],
                    emb_dict[model_name][np.array(test_idx)], method, n_dims)
            except Exception:
                reductions[(model_name, method, n_dims)] = None
        if reductions[(model_name, method, n_dims)] is None:
            continue
        X_train, X_test = reductions[(model_name, method, n_dims)]
        feat_cols = [f"red_{i}" for i in range(n_dims)]
        train_aug, test_aug = train_df.copy(), test_df.copy()
        train_aug[feat_cols] = X_train
        test_aug[feat_cols] = X_test

        hp, score = _tune_hps(train_aug, _with_gap(feat_cols), domain_col, inner_splits, fixed_hp)
        if hp is None:
            continue
        res = engine.fit_and_eval(train_aug, test_aug, _with_gap(feat_cols), domain_col,
                                  "_target", *hp, id_col="_obs_id")
        if res is None:
            continue
        entry = {"model": model_name, "method": method, "n_dims": n_dims, "domain": domain_col,
                 "fold_id": fold_id, "screen_f1": config_scores[(model_name, method, n_dims,
                                                                 domain_col)],
                 "best_alpha": hp[0], "best_lb": hp[1], "best_ls": hp[2], "best_score": score,
                 "y_true": [float(v) for v in res["y_true"]],
                 "y_pred": [float(v) for v in res["y_pred"]],
                 "y_prob": [float(v) for v in res["y_prob"]],
                 "ids": [int(v) for v in res["ids"]]}
        p2_done.append(entry)
        _dump_json_atomic(p2_done, p2_path)
        results.append(entry)
    if not results:
        return None

    winner = max(results, key=lambda r: r["best_score"])
    config = f"{winner['model']}/{winner['method']}/{winner['n_dims']}/{winner['domain']}"
    return _prediction_rows(fold_id, winner, config, test_df, group_col, _SHARED["meta_cols"])


def _outer_fold_feature_set_worker(job):
    """One outer split of a model on named feature sets (cognitive or top-down)."""
    feat_sets, domains = _SHARED["feat_sets"], _SHARED["domains"]
    group_col, top_k, fixed_hp = _SHARED["group_col"], _SHARED["top_k"], _SHARED["fixed_hp"]
    fold_id = job["fold_id"]
    p1_path, p2_path = Path(job["p1_path"]), Path(job["p2_path"])

    train_df, test_df = _fold_frames(job)
    y_train = train_df["_target"].values.astype(int)
    if len(np.unique(y_train)) < 2 or len(y_train) < 5:
        return None
    inner_splits = _inner_cv_splits(train_df, y_train, group_col)

    # Phase 1: every (feature set, domain) at the fixed HPs.
    p1_done = _load_json(p1_path, [])
    config_scores = {(e["emb_key"], e["domain"]): e["score"] for e in p1_done}
    for set_key, feat_cols in feat_sets.items():
        for domain_col in domains:
            if (set_key, domain_col) in config_scores:
                continue
            scores = []
            for tr, vl in inner_splits:
                res = engine.fit_and_eval(train_df.iloc[tr].copy().reset_index(drop=True),
                                          train_df.iloc[vl].copy().reset_index(drop=True),
                                          feat_cols, domain_col, "_target", *fixed_hp)
                if res is None or len(np.unique(res["y_true"])) < 2:
                    continue
                scores.append(_selection_f1(res["y_true"], res["y_pred"]))
            if scores:
                config_scores[(set_key, domain_col)] = float(np.mean(scores))
                p1_done.append({"emb_key": set_key, "domain": domain_col,
                                "score": config_scores[(set_key, domain_col)]})
                _dump_json_atomic(p1_done, p1_path)
    if not config_scores:
        return None

    top = sorted(config_scores, key=lambda k: config_scores[k], reverse=True)
    if top_k > 0:
        top = top[:top_k]

    p2_done = _p2_checkpoint(p2_path)
    done = {(e["emb_key"], e["domain"]): e for e in p2_done}
    results = [done[k] for k in top if k in done]
    for set_key, domain_col in top:
        if (set_key, domain_col) in done:
            continue
        feat_cols = feat_sets[set_key]
        hp, score = _tune_hps(train_df, feat_cols, domain_col, inner_splits, fixed_hp)
        if hp is None:
            continue
        res = engine.fit_and_eval(train_df.copy(), test_df.copy(), feat_cols, domain_col,
                                  "_target", *hp, id_col="_obs_id")
        if res is None:
            continue
        entry = {"emb_key": set_key, "domain": domain_col, "fold_id": fold_id,
                 "feat_cols": feat_cols, "screen_f1": config_scores[(set_key, domain_col)],
                 "best_alpha": hp[0], "best_lb": hp[1], "best_ls": hp[2], "best_score": score,
                 "y_true": [float(v) for v in res["y_true"]],
                 "y_pred": [float(v) for v in res["y_pred"]],
                 "y_prob": [float(v) for v in res["y_prob"]],
                 "ids": [int(v) for v in res["ids"]]}
        p2_done.append(entry)
        _dump_json_atomic(p2_done, p2_path)
        results.append(entry)
    if not results:
        return None

    winner = max(results, key=lambda r: r["best_score"])
    config = f"{_SHARED['config_prefix']}{winner['emb_key']}/{winner['domain']}"
    return _prediction_rows(fold_id, winner, config, test_df, group_col, [])


# --- Data ----------------------------------------------------------------------------------
def dataset_path(cohort, tasks):
    """The cohort's dataset; WRAP's regional tasks read the copy with the regional DVRs."""
    regional = any(engine.QUANTILE_TASKS.get(t, ("",))[0] in engine.WRAP_PIB_REGION_COLS.values()
                   for t in tasks)
    if cohort == "wrap" and regional:
        return Path(P.WRAP_REGIONAL_DATASET)
    return Path(getattr(P, COHORTS[cohort]["dataset"]))


def load_data(data_file, cohort):
    """The dataset with domain columns, restricted to rows with complete cognitive scores.

    Every model is fit on the same rows, so the cognitive model's population
    applies to all of them.
    """
    df = engine.add_domain_columns(pd.read_csv(data_file))
    before = len(df)
    if cohort == "wrap":
        df = df[engine.wrap_completeness_mask(df)]
    else:
        df = df.dropna(subset=[c for c in engine.COGNITIVE_TEST_COLS if c in df.columns])
    logger.info("Data %s: kept %d of %d rows with complete cognitive scores",
                data_file.name, len(df), before)
    return df


def merge_feature_file(df, features_file, cohort):
    """Left-merge the top-down feature table; returns (df, its feature columns).

    Row order is kept, so outer splits match the other models' runs.
    """
    spec = COHORTS[cohort]
    feat_keys, keys = spec["feature_keys"], spec["dataset_keys"]
    feat_df = pd.read_csv(features_file, dtype={"record_id": str, "participant_id": str})
    if "VisNo" in feat_df.columns:
        feat_df["VisNo"] = pd.to_numeric(feat_df["VisNo"], errors="coerce").astype("Int64")
    cols = [c for c in feat_df.columns if c not in feat_keys]
    feat_df = feat_df[feat_keys + cols].rename(columns=dict(zip(feat_keys, keys)))
    if feat_df.duplicated(keys).any():
        raise SystemExit(f"{features_file} is not unique on {feat_keys}")
    clash = sorted(set(df.columns) & set(cols))
    if clash:
        raise SystemExit(f"Top-down column(s) {clash} already exist in the dataset")
    df = df.merge(feat_df, on=keys, how="left", validate="one_to_one")
    logger.info("Top-down features %s: %d columns %s; %d of %d rows complete",
                Path(features_file).name, len(cols), cols,
                int(df[cols].notna().all(axis=1).sum()), len(df))
    return df, cols


def _pib_gap_mask(df, task, pib_max_gap_years):
    """WRAP amyloid tasks: rows whose scan lies within the gap limit (all True otherwise)."""
    gap_col = engine.TASK_GAP_DAYS_COLS.get(task)
    if not (gap_col and pib_max_gap_years is not None and gap_col in df.columns):
        return pd.Series(True, index=df.index)
    keep = pd.to_numeric(df[gap_col], errors="coerce") <= pib_max_gap_years * engine.DAYS_PER_YEAR
    logger.info("  %s: scan within %.1f y -> kept %d of %d rows", task, pib_max_gap_years,
                int(keep.sum()), len(keep))
    return keep


def _build_task_valid_df(df, task, pib_max_gap_years):
    """(rows with a label, their mask in *df*). The gap filter comes before the labels,
    so in-sample quartiles are cut over exactly the modelled rows."""
    eligible = _pib_gap_mask(df, task, pib_max_gap_years)
    target = engine.build_labels(df[eligible], task).reindex(df.index)
    valid_mask = target.notna().values
    valid_df = df[valid_mask].copy().reset_index(drop=True)
    valid_df["_target"] = target[valid_mask].values
    valid_df["_obs_id"] = np.arange(len(valid_df))
    return valid_df, valid_mask


# --- Demographics-only reference (Table 5) -------------------------------------------------
#: The predictors: age, sex (female = 1) and years of education.
DEMOGRAPHIC_COLS = ["info06_age", "info04_sex", "occup01_edu"]
#: Inverse regularization strength, fixed at scikit-learn's default.
DEMOGRAPHICS_C = 1.0
DEMOGRAPHICS_SEED = 42


def _demographic_matrix(valid_df):
    sex = valid_df["info04_sex"].map({1: 0, 2: 1})
    X = pd.DataFrame({"info06_age": pd.to_numeric(valid_df["info06_age"], errors="coerce"),
                      "info04_sex": sex,
                      "occup01_edu": pd.to_numeric(valid_df["occup01_edu"], errors="coerce")})
    if X.isna().any(axis=None):
        raise SystemExit(f"{int(X.isna().any(axis=1).sum())} rows miss a demographic predictor")
    return X[DEMOGRAPHIC_COLS].to_numpy(dtype=float)


def run_demographics(df, args, out_dir):
    """L1 logistic regression on the demographics alone, over the same splits as the
    models; predictions go to ``demographics_predictions.csv``."""
    group_col = COHORTS[args.cohort]["group_col"]
    writer = _PredictionWriter(out_dir / labels.PREDICTIONS.format(phase="demographics"), [])
    config = f"l1_logreg_C={DEMOGRAPHICS_C:g}"
    for task in args.tasks:
        valid_df, _ = _build_task_valid_df(df, task, args.pib_max_gap_years)
        splits = _stratified_group_shuffle_splits(
            valid_df["_target"].values, valid_df[group_col].values,
            args.n_repeats, args.test_size, args.mccv_seed)
        X, y = _demographic_matrix(valid_df), valid_df["_target"].to_numpy(dtype=int)
        for fold_id, (tr, te) in enumerate(splits):
            if fold_id < args.fold_start:
                continue
            scaler = StandardScaler().fit(X[tr])
            est = LogisticRegression(penalty="l1", solver="liblinear", C=DEMOGRAPHICS_C,
                                     max_iter=1000, random_state=DEMOGRAPHICS_SEED)
            est.fit(scaler.transform(X[tr]), y[tr])
            prob = est.predict_proba(scaler.transform(X[te]))[:, 1]
            test = valid_df.iloc[te]
            writer.write(task, [
                {"fold_id": fold_id, "record_id": rid, "obs_id": int(oid), "y_true": int(yt),
                 "final_pred": int(p >= 0.5), "final_prob": float(p), "final_config": config}
                for rid, oid, yt, p in zip(test[group_col], test["_obs_id"], y[te], prob)])
        logger.info("demographics | %s: %d rows, %d splits", task, len(valid_df),
                    len(splits) - args.fold_start)
    writer.close()


# --- Running the splits -----------------------------------------------------------------------
def _run_folds(jobs, worker, workers, context):
    """Run *jobs*, yielding (fold_id, result) as each finishes; failures are logged."""
    if not jobs:
        return
    if workers <= 1:
        for job in jobs:
            try:
                yield job["fold_id"], worker(job)
            except Exception:
                logger.error("%s fold %d failed:\n%s", context, job["fold_id"],
                             traceback.format_exc())
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
        futures = {pool.submit(worker, job): job["fold_id"] for job in jobs}
        for future in as_completed(futures):
            fold_id = futures[future]
            try:
                yield fold_id, future.result()
            except Exception:
                logger.error("%s fold %d failed:\n%s", context, fold_id, traceback.format_exc())


class _PredictionWriter:
    """Appends prediction rows to ``<phase>_predictions.csv``, skipping rows already there."""

    def __init__(self, path, meta_cols):
        self.path = Path(path)
        self.fields = PREDICTION_COLUMNS + [c for c in meta_cols if c not in PREDICTION_COLUMNS]
        self.written = set()
        if self.path.exists():
            ex = pd.read_csv(self.path, usecols=["task", "fold_id", "obs_id"])
            self.written = set(zip(ex["task"], ex["fold_id"], ex["obs_id"]))
        needs_header = not self.path.exists()
        self.f = self.path.open("a", newline="")
        self.writer = csv.DictWriter(self.f, fieldnames=self.fields, extrasaction="ignore")
        if needs_header:
            self.writer.writeheader()

    def write(self, task, rows):
        for row in rows or []:
            key = (task, row["fold_id"], row["obs_id"])
            if key in self.written:
                continue
            out = {**row, "task": task, "y_true": int(row["y_true"]),
                   "final_pred": int(row["final_pred"])}
            self.writer.writerow(out)
            self.written.add(key)
        self.f.flush()

    def close(self):
        self.f.close()


def run_phase(phase, df, args, out_dir, feat_sets=None):
    """Run one phase over every task; predictions go to ``<phase>_predictions.csv``."""
    spec = COHORTS[args.cohort]
    group_col = spec["group_col"]
    domains = [d for d in args.domains if d in df.columns]
    meta_cols = []
    if phase == "embedding":
        meta_cols = [labels.VISIT_KEY[args.cohort]]
        if args.cohort == "wrap":
            gap_cols = sorted({engine.TASK_GAP_DAYS_COLS[t] for t in args.tasks
                               if t in engine.TASK_GAP_DAYS_COLS}) or ["pib_index_gap_days"]
            meta_cols += gap_cols
        meta_cols = [c for c in meta_cols if c in df.columns]
    writer = _PredictionWriter(out_dir / labels.PREDICTIONS.format(phase=phase), meta_cols)

    embeddings = {}
    if phase == "embedding":
        factory = EmbeddingFactory(P.EMBEDDING_CACHE_DIR[args.cohort])
        texts = df[spec["text_col"]].fillna("").tolist()
        for model_name in args.models:
            embeddings[model_name] = factory.get(model_name, texts, df[group_col].values)

    fixed_hp = (args.alpha, args.lambda_b, args.lambda_s)
    for task in args.tasks:
        logger.info("=== %s | %s", phase, task)
        valid_df, valid_mask = _build_task_valid_df(df, task, args.pib_max_gap_years)
        splits = _stratified_group_shuffle_splits(
            valid_df["_target"].values, valid_df[group_col].values,
            args.n_repeats, args.test_size, args.mccv_seed)
        gap_col = engine.gap_feature_for_task(task)
        if gap_col not in valid_df.columns:
            gap_col = None

        # Only the columns the workers read.
        _SHARED.clear()
        _SHARED.update(group_col=group_col, domains=domains, top_k=args.top_k,
                       fixed_hp=fixed_hp, meta_cols=meta_cols)
        if phase == "embedding":
            feature_cols = [gap_col] if gap_col else []
            _SHARED.update(embeddings={m: e[valid_mask].astype(np.float32)
                                       for m, e in embeddings.items()},
                           methods=args.methods, dims=args.dims, gap_feature_col=gap_col)
            worker = _outer_fold_embedding_worker
        else:
            task_sets = {k: v + [gap_col] if gap_col else v for k, v in feat_sets.items()}
            feature_cols = sorted({c for v in task_sets.values() for c in v})
            _SHARED.update(feat_sets=task_sets,
                           config_prefix="" if phase == "top_down" else "cognitive_")
            worker = _outer_fold_feature_set_worker
        keep = list(dict.fromkeys([group_col, "_target", "_obs_id", *domains, *feature_cols,
                                   *meta_cols]))
        # Records round trip: the columns get the dtypes the fits were written for.
        _SHARED["df"] = pd.DataFrame(valid_df[keep].to_dict("records"))

        cache_dir = out_dir / "fold_cache" / phase / task
        cache_dir.mkdir(parents=True, exist_ok=True)
        jobs = []
        n_cached = 0
        for fold_id, (train_idx, test_idx) in enumerate(splits):
            if fold_id < args.fold_start:
                continue
            cached = cache_dir / f"fold_{fold_id}.json"
            if cached.exists():
                rows = _load_json(cached, None)
                if rows:
                    writer.write(task, rows)
                    n_cached += 1
                    continue
            jobs.append({"fold_id": fold_id, "train_idx": train_idx.tolist(),
                         "test_idx": test_idx.tolist(),
                         "p1_path": str(cache_dir / f"fold_{fold_id}_p1.json"),
                         "p2_path": str(cache_dir / f"fold_{fold_id}_p2.json")})
        logger.info("  %d rows, %d splits from %d: %d cached, %d to run", len(valid_df),
                    len(splits) - args.fold_start, args.fold_start, n_cached, len(jobs))

        for i, (fold_id, rows) in enumerate(_run_folds(jobs, worker, args.workers,
                                                       f"{phase}/{task}"), 1):
            if rows:
                _dump_json_atomic(rows, cache_dir / f"fold_{fold_id}.json")
                writer.write(task, rows)
            logger.info("  %s %s fold %d done [%d/%d]%s", phase, task, fold_id, i, len(jobs),
                        "" if rows else " (no prediction)")
    writer.close()


# --- CLI -----------------------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(
        prog="python -m src.model.pipeline", description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--cohort", required=True, choices=list(COHORTS))
    p.add_argument("--phase", default="all", choices=["all", "embedding", "cognitive", "top_down", "demographics"],
                   help="all = embedding + cognitive. top_down fits the top-down features "
                        "(data_paths.TOP_DOWN_FEATURES) in place of the cognitive scores. "
                        "demographics: L1 logistic regression on age, sex and education "
                        "(the reference of Table 5).")
    p.add_argument("--cog_battery", default="native", choices=["native", "harmonized"],
                   help="Cognitive feature sets: the cohort's own, or the 10 tests both "
                        "cohorts share and their mean.")
    p.add_argument("--tasks", nargs="+", choices=engine.TASKS, default=None, metavar="TASK",
                   help="Default: the cohort's main tasks. Any of: " + " ".join(engine.TASKS))
    p.add_argument("--models", nargs="+", choices=ALL_MODELS, default=None, metavar="MODEL",
                   help="Embedding models. Default: the cohort's models.")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--dims", nargs="+", type=int, default=None,
                   help="Reduced dimensions. Default: IRAP 1 4 13, WRAP 1 3 10.")
    p.add_argument("--domains", nargs="+", choices=engine.DOMAIN_CONTEXTS, default=None,
                   help="HMDR domain groupings. Default: IRAP all 7, WRAP the first 4.")
    p.add_argument("--top_k", type=int, default=1,
                   help="Configurations kept from Phase 1 for Phase 2 (0 = all).")
    p.add_argument("--alpha", type=float, default=1.0, help="Phase-1 alpha.")
    p.add_argument("--lambda_b", type=float, default=0.2, help="Phase-1 lambda_b.")
    p.add_argument("--lambda_s", type=float, default=0.1, help="Phase-1 lambda_s.")
    p.add_argument("--tune_metric", default="f1", choices=["f1"],
                   help="Selection metric of both phases: F1 of the positive class.")
    p.add_argument("--n_repeats", type=int, default=1000, help="Monte Carlo CV splits.")
    p.add_argument("--mccv_seed", type=int, default=42)
    p.add_argument("--test_size", type=float, default=0.2,
                   help="Share of participants held out per split.")
    p.add_argument("--pib_max_gap_years", type=float, default=8.0,
                   help="WRAP amyloid tasks: keep visits within this many years of the scan.")
    out = p.add_mutually_exclusive_group(required=True)
    out.add_argument("--run", choices=list(labels.RUNS),
                     help="Write to data_paths.RUNS_DIR/<run>.")
    out.add_argument("--output_dir", type=Path, help="Write here instead.")
    p.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)),
                   help="Parallel processes, one split each.")
    p.add_argument("--fold_start", type=int, default=0,
                   help="Skip splits below this one (to divide a run across jobs).")
    p.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def _write_run_info(out_dir, args):
    lines = ["## Command", " ".join([sys.executable, "-m", "src.model.pipeline", *sys.argv[1:]]),
             "", "## Arguments"]
    lines += [f"  --{k} = {v}" for k, v in sorted(vars(args).items())]
    lines += ["", "## Phase-2 HP grid",
              f"  alpha    = {engine.ALPHA_GRID}",
              f"  lambda_b = {engine.LAMBDA_B_GRID}",
              f"  lambda_s = {engine.LAMBDA_S_GRID}",
              "  keeping lambda_b >= lambda_s and not alpha == lambda_b == lambda_s,",
              "  plus the Phase-1 HPs", ""]
    (out_dir / "run_info.txt").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    args = build_parser().parse_args(argv)
    spec = COHORTS[args.cohort]
    args.tasks = args.tasks or [key for _, key in labels.MAIN_TASKS[args.cohort]]
    args.models = args.models or MODELS[args.cohort]
    args.dims = args.dims or spec["dims"]
    args.domains = args.domains or spec["domains"]
    out_dir = Path(args.output_dir) if args.output_dir else Path(P.RUNS_DIR) / labels.RUNS[args.run]
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_run_info(out_dir, args)

    logging.basicConfig(level=getattr(logging, args.log_level),
                        format="%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(out_dir / "pipeline.log", encoding="utf-8")])
    logger.info("Run %s: cohort=%s phase=%s tasks=%s", out_dir, args.cohort, args.phase, args.tasks)

    df = load_data(dataset_path(args.cohort, args.tasks), args.cohort)

    if args.phase in ("all", "embedding"):
        run_phase("embedding", df, args, out_dir)
    if args.phase in ("all", "cognitive"):
        if args.cog_battery == "harmonized":
            df = engine.add_harmonized_cognition(df)
            sets = engine.HARMONIZED_COG_FEATURE_SETS
        else:
            sets = engine.COG_FEATURE_SETS[args.cohort]
        feat_sets = {f"{k}": [c for c in v if c in df.columns] for k, v in sets.items()}
        run_phase("cognitive", df, args, out_dir, {k: v for k, v in feat_sets.items() if v})
    if args.phase == "top_down":
        df, cols = merge_feature_file(df, P.TOP_DOWN_FEATURES[args.cohort], args.cohort)
        run_phase("top_down", df, args, out_dir, {"top_down": cols})
    if args.phase == "demographics":
        run_demographics(df, args, out_dir)
    logger.info("Done: %s", out_dir)


if __name__ == "__main__":
    main()
