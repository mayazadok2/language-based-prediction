"""Figure 2 and Supplementary Table 10: positive-class F1 of Class-size prior,
the three models and Any positive on each region's Q1, Median and Q4 task, in
both cohorts, each region cut in-sample over its own task's rows."""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.labels import REGIONAL_TASKS, REGIONS  # noqa: E402
from src.outputs import performance as pf  # noqa: E402
from src.outputs import stats as st  # noqa: E402
from src.outputs import style  # noqa: E402

COLUMNS = (pf.RANDOM, *pf.MODELS, pf.ANY)
QUARTILES = ("Q1", "Median", "Q4")


def table() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(metrics, tests) for both cohorts' regional tasks."""
    return pf.table([(c, REGIONAL_TASKS[c], pf.regional_models(c)) for c in ("irap", "wrap")],
                    COLUMNS)


def draw_grid(metrics: pd.DataFrame, tests: pd.DataFrame, out: Path) -> Path:
    """Rows Q1/Median/Q4, columns the regions; each panel an IRAP and a WRAP
    cluster of bars with 95% CIs (clipped at 0), stars on the bars below their
    cluster's best."""
    q = {(r.Cohort, r.Task, r.B): r.q for r in tests.itertuples()}
    cohorts = ("IRAP", "WRAP")
    regions = list(REGIONS.values())
    style.apply()
    fig_w, fig_h = style.LANDSCAPE_WIDTH_IN, 4.6
    fig, axes = plt.subplots(len(QUARTILES), len(regions), figsize=(fig_w, fig_h),
                             sharex=True, sharey=True, squeeze=False)
    width = 0.8 / len(COLUMNS)
    offsets = (np.arange(len(COLUMNS)) - (len(COLUMNS) - 1) / 2) * width
    for r, quartile in enumerate(QUARTILES):
        for c, region in enumerate(regions):
            ax = axes[r, c]
            label = f"{region} {quartile}"
            for g, cohort in enumerate(cohorts):
                row = metrics[(metrics["Cohort"] == cohort) & (metrics["Task"] == label)].iloc[0]
                x = g + offsets
                mean = np.array([row[f"{m} F1"] for m in COLUMNS])
                low = np.array([max(row[f"{m} F1 CI low"], 0) for m in COLUMNS])
                high = np.array([row[f"{m} F1 CI high"] for m in COLUMNS])
                ax.axvspan(g - 0.48, g + 0.48, color=style.COHORT_FIGURE_COLOR[cohort.lower()],
                           zorder=0, linewidth=0)
                ax.bar(x, mean, width * 0.9, color=[style.MODEL_COLORS[m] for m in COLUMNS],
                       linewidth=0, yerr=[mean - low, high - mean],
                       error_kw=dict(elinewidth=0.6, capsize=1.2, capthick=0.6, ecolor="black"))
                for xi, top, m in zip(x, high, COLUMNS):
                    marks = st.stars(q.get((cohort, label, m), 1.0))
                    if marks:
                        ax.text(xi, top + 0.01, "\n".join(marks), ha="center", va="bottom",
                                fontsize=style.SMALL_FS, linespacing=0.55)
            ax.set_xticks(range(len(cohorts)), cohorts)
            ax.tick_params(axis="x", length=0)
            ax.set_xlim(-0.5, len(cohorts) - 0.5)
            ax.set_ylim(0, 0.9)
            ax.set_yticks([0, 0.4, 0.8])
            ax.grid(axis="y", color="#dddddd", linewidth=0.5)
            ax.spines[["top", "right"]].set_visible(False)
            if r == 0:
                ax.set_title(region, fontweight="bold")
            if c == 0:
                ax.set_ylabel(quartile)
    handles = [plt.Rectangle((0, 0), 1, 1, color=style.MODEL_COLORS[m]) for m in COLUMNS]
    fig.legend(handles, list(COLUMNS), loc="lower center", ncol=len(handles), frameon=False)
    fig.supylabel("F1")
    fig.tight_layout(rect=(0, 0.3 / fig_h, 1, 1))
    fig.savefig(out, dpi=style.DPI)
    plt.close(fig)
    return out
