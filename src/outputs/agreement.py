"""How often the three models agree: Table 3 and Supplementary Tables 4 and 7
(how many of the three were correct), Figure 1 and Supplementary Figure 1 (the
six patterns in which they disagree). Every share is computed per split and
then averaged over the splits.
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.labels import COG_SHORT, EMB_SHORT, TOP_DOWN_SHORT  # noqa: E402
from src.outputs import stats as st  # noqa: E402
from src.outputs import style  # noqa: E402
from src.outputs.performance import Models, model_frames  # noqa: E402

#: Table 3's columns: how many of the three models were correct.
N_CORRECT = ("All three incorrect", "One model correct", "Two models correct",
             "Three models correct")
#: A pattern is which of (Emb, Cog, Top-down) were correct. The six in which
#: they disagree, in the figures' order.
DISAGREEMENTS = ((True, True, False), (True, False, True), (False, True, True),
                 (False, True, False), (True, False, False), (False, False, True))
_NAMES = (EMB_SHORT, COG_SHORT, TOP_DOWN_SHORT)
CLASS_ROWS = ((1, "Actual Positive"), (0, "Actual Negative"))


def pattern_name(pattern) -> str:
    names = [n for n, ok in zip(_NAMES, pattern) if ok]
    return " + ".join(names) + " correct" if len(names) > 1 else f"Only {names[0]} correct"


def _emb_cog_td(models: Models, task: str) -> list[pd.DataFrame]:
    cog, emb, td = model_frames(models, task)
    return [emb, cog, td]


def n_correct(models: Models, task: str, cls: int | None = None) -> tuple[list[float], float]:
    """(share of observations 0, 1, 2, 3 models got right, mean observations
    per split), over one class or both. Joined on the predictions alone: an
    observation missing a probability still counts."""
    merged = st.join_predictions(_emb_cog_td(models, task), keep_missing_prob=True)
    if cls is not None:
        merged = merged[merged["y_true"].astype(int) == cls]
    shares, counts = [], []
    for _, g in merged.groupby("fold_id"):
        y = g["y_true"].astype(int).to_numpy()
        right = np.stack([g[f"pred_{i}"].astype(int).to_numpy() == y for i in range(3)])
        cnt = np.bincount(right.sum(axis=0), minlength=4)
        counts.append(cnt)
        shares.append(cnt / cnt.sum())
    return list(np.mean(shares, axis=0)), float(np.mean(counts, axis=0).sum())


def n_correct_table(spec) -> pd.DataFrame:
    """Table 3 / ST4: *spec* is [(cohort, tasks, models)]."""
    rows = []
    for cohort, tasks, models in spec:
        for label, task in tasks:
            shares, n = n_correct(models, task)
            rows.append({"Cohort": cohort.upper(), "Task": label, "task": task,
                         **dict(zip(N_CORRECT, shares)), "Mean n per split": n})
    return pd.DataFrame(rows)


def class_n_correct_table(spec) -> pd.DataFrame:
    """ST7: each task's positive row over its negative row, each a share of the
    whole task (the class's shares weighted by its mean size per split)."""
    rows = []
    for cohort, tasks, models in spec:
        for label, task in tasks:
            by_class = {k: n_correct(models, task, k) for k in (1, 0)}
            total = sum(n for _, n in by_class.values())
            for k, cls in ((1, "Positive"), (0, "Negative")):
                shares, n = by_class[k]
                rows.append({"Cohort": cohort.upper(), "Task": label, "task": task, "Class": cls,
                             **{c: s * (n / total) for c, s in zip(N_CORRECT, shares)},
                             "Class share": n / total})
    return pd.DataFrame(rows)


def disagreement_shares(models: Models, task: str, cls: int | None = None) -> dict:
    """{pattern: share of the disagreements} for one class or both: each of the
    eight right/wrong patterns' share per split, averaged, then the six mixed
    ones divided by their sum."""
    merged = st.join_predictions(_emb_cog_td(models, task))
    patterns = [tuple(bool(b) for b in bits) for bits in np.ndindex(2, 2, 2)]
    per_split = []
    for _, g in merged.groupby("fold_id"):
        y = g["y_true"].astype(int).to_numpy()
        sel = np.ones_like(y, dtype=bool) if cls is None else y == cls
        if not sel.any():
            continue
        right = np.stack([g[f"pred_{i}"].astype(int).to_numpy()[sel] == y[sel]
                          for i in range(3)], axis=1)
        per_split.append({p: float(np.mean((right == np.array(p)).all(axis=1)))
                          for p in patterns})
    shares = {p: float(np.mean([d[p] for d in per_split])) for p in patterns}
    total = sum(shares[p] for p in DISAGREEMENTS)
    return {p: shares[p] / total for p in DISAGREEMENTS}


def disagreement_table(spec, per_class: bool = False) -> pd.DataFrame:
    """Figure 1 (both classes) or Supplementary Figure 1 (*per_class*)."""
    rows = []
    for cohort, tasks, models in spec:
        for label, task in tasks:
            for cls, actual in (CLASS_ROWS if per_class else ((None, ""),)):
                shares = disagreement_shares(models, task, cls)
                rows.append({"Cohort": cohort.upper(), "Task": label, "task": task,
                             **({"Actual": actual} if per_class else {}),
                             **{pattern_name(p): shares[p] for p in DISAGREEMENTS}})
    return pd.DataFrame(rows)


def draw_disagreements(table: pd.DataFrame, out: Path) -> Path:
    """Horizontal 100% bars, one per task (or per task and class), cohorts
    stacked, each segment labelled with its percentage."""
    style.apply()
    per_class = "Actual" in table
    names = [pattern_name(p) for p in DISAGREEMENTS]
    colors = [style.DISAGREEMENT_COLORS[p] for p in DISAGREEMENTS]
    label_w = 0.25 if per_class else 0.0
    bar_h, gap, task_h, head_h, axis_h = 0.26, 0.14, 0.24, 0.3, 0.42
    blocks = list(table.groupby("Cohort", sort=False))
    heights = []
    for _, block in blocks:
        n_bars = len(block)
        n_tasks = block["Task"].nunique()
        heights.append(head_h + n_tasks * task_h + n_bars * (bar_h + gap) + axis_h)
    legend_h = 0.6
    fig_h = sum(heights) + legend_h
    fig = plt.figure(figsize=(style.TEXT_WIDTH_IN, fig_h))
    top = fig_h
    for (cohort, block), h in zip(blocks, heights):
        ax = fig.add_axes([0, (top - h) / fig_h, 1, h / fig_h])
        ax.set_xlim(-0.01 - (0.27 if per_class else 0.0), 1.03)
        ax.set_ylim(h, 0)
        ax.axis("off")
        ax.add_patch(plt.Rectangle((ax.get_xlim()[0], 0), 2, head_h * 0.9,
                                   color=style.COHORT_FIGURE_COLOR[cohort.lower()], lw=0))
        ax.text(ax.get_xlim()[0] + 0.005, head_h * 0.45, cohort, va="center", fontweight="bold")
        y = head_h
        x0 = 0.0
        bars_top = y
        for task, rows in block.groupby("Task", sort=False):
            ax.text(ax.get_xlim()[0] + 0.005, y + task_h / 2, task, va="center",
                    fontweight="bold")
            y += task_h
            for _, r in rows.iterrows():
                shares = [r[n] for n in names]
                texts = [f"{v:.1f}" for v in st.split_percents(shares)]
                x = x0
                if per_class:
                    ax.text(x0 - 0.01, y + bar_h / 2, r["Actual"], ha="right", va="center")
                for share, text, color in zip(shares, texts, colors):
                    ax.add_patch(plt.Rectangle((x, y), share, bar_h, facecolor=color,
                                               edgecolor="black", lw=0.4, zorder=2))
                    if share > 0.035:
                        ax.text(x + share / 2, y + bar_h / 2, text, ha="center", va="center",
                                color=style.ink_on(color), zorder=3)
                    else:
                        ax.text(x + share / 2, y - 0.02, text, ha="center", va="bottom",
                                zorder=3)
                    x += share
                ax.add_patch(plt.Rectangle((x0, y), 1, bar_h, fill=False, edgecolor="black",
                                           lw=0.8, zorder=3))
                y += bar_h + gap
        for tick in (0, 0.25, 0.5, 0.75, 1.0):
            ax.plot([tick, tick], [bars_top, y], color="#dddddd", lw=0.5, zorder=0)
            ax.plot([tick, tick], [y, y + 0.05], color="black", lw=0.8)
            ax.text(tick, y + 0.08, f"{tick * 100:g}", ha="center", va="top")
        ax.plot([0, 1], [y, y], color="black", lw=0.8)
        top -= h
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="black", lw=0.4)
               for c in colors]
    # Matplotlib fills the legend column by column: interleave so the pairs
    # make the first row and the single models the second.
    order = [0, 3, 1, 4, 2, 5]
    fig.legend([handles[i] for i in order], [names[i] for i in order], loc="lower center",
               ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.2, columnspacing=1.5)
    fig.savefig(out, dpi=style.DPI, bbox_inches="tight")
    plt.close(fig)
    return out
