"""Supplementary Table 12 (mean and SD of the non-binary top-down features) and
Supplementary Figure 3 (the share of "yes" per binary feature, with the 10%/90%
prevalence screen), over the observations the top-down model was scored on."""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.labels import MAIN_TASKS, VISIT_KEY  # noqa: E402
from src.outputs import sources, style  # noqa: E402
from src.paths import P  # noqa: E402

LOW, HIGH = 10.0, 90.0
#: Non-binary features, in the table's order, with display names.
CONTINUOUS = {"filled_pauses": "Filled Pauses", "false_starts": "False Starts",
              "repetitions": "Repetitions", "open_closed_ratio": "Open Closed Ratio",
              "pronoun_noun_ratio": "Pronoun Noun Ratio", "TTR": "TTR",
              "mean_zipf": "Frequency", "correct_ciu": "Correct CIU"}
#: Binary features scored by the LLM, in the figure's order. Five of them fall
#: outside the 10%-90% band and are screened out of the model;
#: improbable_interpretation (which fails the annotator test) is not shown.
BINARY = {"short_sentences": "Short Sentences", "tom_mother": "ToM Mother",
          "tom_boy": "ToM Boy", "tom_girl": "ToM Girl",
          "probable_speculation": "Probable Speculation", "empathy": "Empathy",
          "criticise_characters": "Criticise Characters",
          "lightheartedness": "Lightheartedness",
          "sad_depressed_despaired": "Sad Depressed Despaired", "irritability": "Irritability"}


def scored_keys(cohort: str) -> pd.DataFrame:
    """The (record_id, visit) of every observation the top-down model scored on
    any main task. Top-down predictions name observations by their position in
    the task's sample (obs_id), which the main run's embedding predictions map
    to visits."""
    visit = VISIT_KEY[cohort]
    keys = []
    for _, task in MAIN_TASKS[cohort]:
        td = sources.predictions(f"top_down_{cohort}", "top_down", task)
        if visit in td:
            keys.append(td[["record_id", visit]].drop_duplicates())
            continue
        main = sources.predictions(f"main_{cohort}", "embedding", task)
        lookup = main[["obs_id", "record_id", visit]].drop_duplicates()
        obs = td[["obs_id", "record_id"]].drop_duplicates()
        joined = obs.merge(lookup, on="obs_id", how="left", suffixes=("", "_main"))
        if joined[visit].isna().any() or (joined["record_id"] != joined["record_id_main"]).any():
            raise SystemExit(f"{cohort} {task}: top-down observations do not match the main run's")
        keys.append(joined[["record_id", visit]])
    out = pd.concat(keys).drop_duplicates()
    if cohort == "wrap":
        out["VisNo"] = out["VisNo"].astype(float)
        out = out.drop_duplicates()
    return out


def _features(path: Path, cohort: str) -> pd.DataFrame:
    df = pd.read_csv(sources._note(path), dtype={"record_id": str}, encoding="utf-8-sig")
    if cohort == "wrap":
        df["VisNo"] = df["VisNo"].astype(float)
    return df


def sample(cohort: str) -> pd.DataFrame:
    """The scored observations with the top-down features and every binary
    feature the LLM scored."""
    keys = scored_keys(cohort)
    on = ["record_id", VISIT_KEY[cohort]]
    td = _features(P.TOP_DOWN_FEATURES[cohort], cohort)[on + list(CONTINUOUS)]
    ann = _features(P.ANNOTATIONS_DIR / cohort / f"{cohort}_annotations.csv", cohort)
    out = keys.merge(td, on=on, how="left").merge(ann[on + list(BINARY)], on=on, how="left")
    if len(out) != len(keys):
        raise SystemExit(f"{cohort}: duplicate keys in the feature tables")
    return out


def tables() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(descriptives, prevalence, n per cohort)."""
    desc, prev, n = [], [], {}
    for cohort in ("irap", "wrap"):
        df = sample(cohort)
        n[cohort] = len(df)
        for f, name in CONTINUOUS.items():
            v = pd.to_numeric(df[f], errors="coerce").dropna()
            desc.append({"Cohort": cohort.upper(), "feature": f, "Feature": name,
                         "n": len(v), "Mean": float(v.mean()),
                         "SD": float(v.std(ddof=1)) if len(v) > 1 else np.nan})
        for f, name in BINARY.items():
            v = pd.to_numeric(df[f], errors="coerce").dropna()
            n_yes = int((v == 1).sum())
            pct = 100.0 * n_yes / len(v) if len(v) else np.nan
            prev.append({"Cohort": cohort.upper(), "feature": f, "Feature": name,
                         "n": len(v), "n yes": n_yes, "% yes": pct,
                         "Excluded": bool(pct < LOW or pct > HIGH)})
    return pd.DataFrame(desc), pd.DataFrame(prev), n


def fmt3(value: float) -> str:
    """Three significant figures, without exponent notation."""
    if not np.isfinite(value):
        return "–"
    if value == 0:
        return "0"
    return f"{value:.{max(0, 2 - int(np.floor(np.log10(abs(value)))))}f}"


def draw_prevalence(prev: pd.DataFrame, out: Path) -> Path:
    style.apply()
    features = list(BINARY)
    cohorts = ("irap", "wrap")
    fig, ax = plt.subplots(figsize=(style.TEXT_WIDTH_IN, 3.6))
    x = np.arange(len(features))
    bar_w = 0.8 / len(cohorts)
    for lo, hi in ((HIGH, 100.0), (0.0, LOW)):
        ax.axhspan(lo, hi, color=style.SCREEN_SHADE, alpha=style.SCREEN_ALPHA, lw=0, zorder=0)
    for level in (LOW, HIGH):
        ax.axhline(level, color=style.SCREEN_SHADE, linestyle="--", linewidth=0.8, zorder=1)
    for i, cohort in enumerate(cohorts):
        pct = prev[prev["Cohort"] == cohort.upper()].set_index("feature")["% yes"]
        ax.bar(x + (i - (len(cohorts) - 1) / 2) * bar_w, [pct[f] for f in features], width=bar_w,
               color=style.COHORT_FIGURE_COLOR[cohort], edgecolor="black", linewidth=0.6,
               zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(BINARY.values(), rotation=40, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.5, len(features) - 0.5)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, LOW, 25, 50, 75, HIGH, 100])
    ax.set_ylabel("Observations labelled yes (%)")
    ax.spines[["top", "right"]].set_visible(False)
    handles = [Patch(facecolor=style.COHORT_FIGURE_COLOR[c], edgecolor="black", linewidth=0.6,
                     label=c.upper()) for c in cohorts]
    handles.append(Patch(facecolor=style.SCREEN_SHADE, alpha=style.SCREEN_ALPHA, edgecolor="none",
                         label=f"excluded (<{LOW:g}% or >{HIGH:g}% yes)"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.42),
              ncol=len(handles), frameon=False, handlelength=1.4, columnspacing=1.2)
    fig.savefig(out, dpi=style.DPI, bbox_inches="tight")
    plt.close(fig)
    return out
