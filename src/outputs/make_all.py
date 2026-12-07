"""Every table and figure of the paper, from the runs' predictions.

    python -m src.outputs.make_all [--runs_dir DIR] [--out_dir DIR]

Writes to the output directory: tables.docx (Tables 1-5, Figures 1-2),
supplementary.docx (Supplementary Tables 1-16 and Figures 1-3), one CSV per
table and figure at full precision, the figures as PNG, and SOURCES.txt
naming every run and input file read.
"""
import argparse
from datetime import date
from pathlib import Path

import pandas as pd

from src.labels import MAIN_TASKS, REGIONAL_TASKS, REGIONS, VISUAL_AMYLOID_TASKS
from src.outputs import agreement, annotation_test, demographics, documents as D
from src.outputs import feature_summary, regional, sources
from src.outputs import performance as pf
from src.paths import P

COHORTS = ("irap", "wrap")
THREE = pf.MODELS
WITH_ANY = (*pf.MODELS, pf.ANY)
ALL_FIVE = (pf.RANDOM, *pf.MODELS, pf.ANY)

# --- Legends ----------------------------------------------------------------------------
_MCCV = "across 1,000 MCCV repetitions"
_CI = "with 95% confidence intervals (t interval on the mean over the repetitions)"
_STARS = "(* q < 0.05, ** q < 0.01, *** q < 0.001)"
_BEST = ("Bold indicates the best-performing approach within each row. Asterisks denote "
         "statistically significant differences from the best-performing approach, based on "
         "paired t-tests over the repetitions")
_BH = ", with Benjamini-Hochberg FDR correction applied to the {n} comparisons within each task"
_BH4 = (_BH.format(n="four") + " (the best-performing approach against each of the other four) "
        + _STARS)
_RANDOM = ("The class-size prior baseline labelled each test-set observation positive "
           "with probability equal to the positive class's prevalence in the task's sample, "
           "drawn independently in each repetition")
_HARM = ("Cognitive models used the harmonized cognitive features described in Supplementary "
         "Methods 1.2.")
_TESTS = ("t is the paired t statistic, with df the number of repetitions minus one. q is the "
          "two-sided p value after Benjamini-Hochberg FDR correction applied to the {n} "
          "comparisons within each task, and sets the asterisks " + _STARS + ".")
_DEMO = (
    "Continuous variables (age, education years, MMSE, and scan-speech interval) are presented "
    "as mean (SD) and were compared using Welch's unequal-variance t-test, reported as t(df), "
    "with df from the Welch–Satterthwaite approximation (hence fractional). Categorical "
    "variables (sex, native-speaker status, and cognitive status) are presented as n (%) and "
    "were compared using Pearson's chi-square test of independence on the 2 × 2 table of group "
    "by variable, without continuity correction, reported as χ²(df); except where any expected "
    "cell count was below 5, where Fisher's exact test was used instead (p only; the exact test "
    "has no test statistic or df). All tests are two-sided, and each variable was tested on the "
    "observations that have it (the group's N minus its NA, n, the number of observations "
    "missing that variable). Tests were not corrected for multiple comparisons; statistically "
    "significant differences (p < 0.05) are shown in bold.")
_AUC = ("Each model is ranked by its predicted probability; the any-positive ensemble by the "
        "maximum of the three models' probabilities. " + _RANDOM
        + ", and it is ranked by those 0/1 labels. ")

SUPPLEMENT = {
    "ST1": ("Supplementary Table 1. IRAP Demographic Characteristics by Classification Task",
            "Participant characteristics within the positive and negative outcome groups for "
            "each classification task in IRAP, over the observations each task's models were "
            "scored on. " + _DEMO),
    "ST2": ("Supplementary Table 2. WRAP Demographic Characteristics by Classification Task",
            "Participant characteristics within the positive and negative outcome groups for "
            "each classification task in WRAP, over the observations each task's models were "
            "scored on (one row per transcript visit). " + _DEMO),
    "ST3": ("Supplementary Table 3. F1 Scores of Constituent Models Using Harmonized Cognitive "
            "Features",
            f"Mean positive-class F1 scores {_MCCV} {_CI}. {_BEST}"
            f"{_BH.format(n='two')} {_STARS}. {_HARM}"),
    "ST4": ("Supplementary Table 4. Distribution of Correct Predictions by Model Agreement "
            "Using Harmonized Cognitive Features",
            f"Percentage of test-set observations, pooled {_MCCV}, that were correctly "
            f"classified by none, one, two, or all three constituent models; each row sums to "
            f"100%. {_HARM}"),
    "ST5": ("Supplementary Table 5. F1 Scores of Constituent Models and Any-Positive Ensemble "
            "Using Harmonized Cognitive Features",
            f"Mean positive-class F1 scores of the constituent models and the any-positive "
            f"ensemble {_MCCV} {_CI}. The any-positive ensemble classified an observation as "
            f"positive if at least one constituent model predicted a positive outcome. {_BEST}"
            f"{_BH.format(n='three')} {_STARS}; the any-positive ensemble is the "
            f"best-performing approach in every task. {_HARM}"),
    "ST6": ("Supplementary Table 6. Pairwise Statistical Comparisons of Constituent Model F1 "
            "Scores",
            "Paired t-tests behind the asterisks in Table 2. In each task, the best-performing "
            "constituent model (bold in Table 2) was compared with each of the other two on the "
            "per-repetition difference in positive-class F1 across {reps} MCCV repetitions. "
            + _TESTS.format(n="two")),
    "ST7": ("Supplementary Table 7. Class-Specific Model Agreement and Disagreement",
            f"Percentage of test-set observations, pooled {_MCCV}, by actual class and by how "
            "many of the three constituent models classified them correctly. Percentages are of "
            "each task's observations, so the eight category cells of a task (both classes) sum "
            "to 100%."),
    "ST8": ("Supplementary Table 8. WRAP Visual Amyloid Classification Performance",
            f"Mean positive-class F1 scores {_MCCV} {_CI}. {_RANDOM}. {_BEST}{_BH4}. Only the "
            "positive class is shown.\n"
            "Amyloid-β burden was determined from expert visual ratings, following the "
            "methodology detailed in 20. Briefly, DVR images were displayed using a standardized "
            "intensity scale and color map and assessed by raters blinded to participants' "
            "clinical and cognitive data. Scans were scored on a 0–3 ordinal scale, ranging from "
            "definitely amyloid-negative to definitely amyloid-positive. For binary "
            "classification, a rating of 0 was categorized as amyloid-negative and ratings of "
            "1–3 as amyloid-positive."),
    "ST9": ("Supplementary Table 9. Pairwise Statistical Comparisons of the Any-Positive "
            "Ensemble and Constituent Models",
            "Paired t-tests behind the asterisks in Table 4. In each task, the best-performing "
            "approach (bold in Table 4) among the class-size prior baseline, the three "
            "constituent models and the any-positive ensemble was compared with each of the "
            "other four on the per-repetition difference in positive-class F1 across {reps} "
            "MCCV repetitions. " + _TESTS.format(n="four")),
    "ST10": ("Supplementary Table 10. Pairwise Statistical Comparisons for Regional Amyloid "
             "Prediction",
             "Paired t-tests behind the asterisks in Figure 2. In each cohort and regional "
             "task, the best-performing approach among the class-size prior baseline, the "
             "three constituent models and the any-positive ensemble was compared with each of "
             "the other four on the per-repetition difference in positive-class F1 across "
             "{reps} MCCV repetitions. Each regional task's quartile cut points were computed "
             "on that region's values within its cohort (shown under each task). "
             + _TESTS.format(n="four")),
    "ST11": ("Supplementary Table 11. Alternative Annotator Test",
             "Agreement between Qwen3.5-9B and three human annotators on the 29 binary "
             "features retained after the prevalence screen, each labelled on 20 descriptions "
             "(10 per cohort; {n} labels per annotator). Agreement among the three human "
             "annotators over all {n} labels was Fleiss' κ = {kappa:.2f}. In the Alternative "
             "Annotator Test, each human annotator was held out in turn and the LLM and the "
             "held-out annotator were each scored by their agreement with the remaining two. "
             "The null hypothesis that the LLM's advantage probability was lower than the "
             "held-out annotator's by more than ε = {eps} was tested with a one-sided Wilcoxon "
             "signed-rank test, with Benjamini-Yekutieli correction applied to the three "
             "comparisons within each feature (q = {q}). The winning rate ω is the proportion "
             "of held-out annotators for which the null hypothesis was rejected; a feature "
             "passed if ω ≥ 0.5, i.e., if the LLM was non-inferior to at least two of the "
             "three. The advantage probability ρ is the probability that the LLM aligned with "
             "the reference at least as well as the held-out annotator, averaged over the three "
             "annotators. The feature that failed (bold) was excluded from subsequent "
             "analyses."),
    "ST12": ("Supplementary Table 12. Descriptive Statistics of Non-Binary Top-Down Features",
             "Mean and standard deviation (SD), shown as mean (SD), of the non-binary top-down "
             "features over the observations the top-down model was scored on, in IRAP "
             "(n = {irap}) and WRAP (n = {wrap}). Feature definitions are provided in "
             "Supplementary Methods 2.2."),
    "ST13": ("Supplementary Table 13. Precision",
             f"Mean positive-class precision {_MCCV} {_CI}. {_RANDOM}. {_BEST}{_BH4}. Only the "
             "positive class is shown."),
    "ST14": ("Supplementary Table 14. Recall",
             f"Mean positive-class recall {_MCCV} {_CI}. {_RANDOM}. {_BEST}{_BH4}. Only the "
             "positive class is shown."),
    "ST15": ("Supplementary Table 15. ROC-AUC", f"Mean ROC-AUC {_MCCV} {_CI}. {_AUC}{_BEST}{_BH4}."),
    "ST16": ("Supplementary Table 16. PR-AUC",
             f"Mean PR-AUC (positive class) {_MCCV} {_CI}. {_AUC}{_BEST}{_BH4}."),
    "SF1": ("Supplementary Figure 1. Per-Class Constituent Models' Predictive Quality and "
            "Agreement",
            f"Test-set observations, pooled {_MCCV}, on which the three constituent models "
            "disagreed, shown separately for the actual positive and actual negative class of "
            "each task. Within each bar, percentages were normalized by that class's number of "
            "disagreements, so each bar sums to 100%. Colors distinguish the six possible "
            "patterns of correct predictions: three in which two constituent models were "
            "correct and three in which only one model was correct."),
    "SF2": ("Supplementary Figure 2. Cookie Theft Picture",
            "The Cookie Theft picture from the Boston Diagnostic Aphasia Examination (BDAE). "
            "Participants were asked to describe the picture; their spoken descriptions were "
            "recorded and transcribed for feature extraction."),
    "SF3": ("Supplementary Figure 3. Binary Linguistic Feature Prevalence",
            "Percentage of observations labelled “Yes” for each binary feature in IRAP "
            "(n = {irap}) and WRAP (n = {wrap}), over the observations the top-down model was "
            "scored on. Shaded regions indicate features with low variability, defined as a "
            "“Yes” prevalence below 10% or above 90%; these features were excluded from "
            "subsequent analyses. The CIU items, which enter the model only as their sum, and "
            "improbable interpretation, excluded after the Alternative Annotator Test, are not "
            "shown."),
}


def _reps(tests: pd.DataFrame) -> str:
    reps = sorted(set(tests["df"].astype(int) + 1))
    if len(reps) != 1:
        raise SystemExit(f"tests over differing numbers of repetitions: {reps}")
    return f"{reps[0]:,}"


def _item(doc, key: str) -> None:
    D.page(doc, SUPPLEMENT[key][0])


def _legend(doc, key: str, **fmt) -> None:
    D.paragraph(doc, SUPPLEMENT[key][1].format(**fmt))


def build(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)

    def csv(df: pd.DataFrame, name: str) -> pd.DataFrame:
        df.to_csv(out / f"{name}.csv", index=False)
        return df

    main = [(c, MAIN_TASKS[c], pf.main_models(c)) for c in COHORTS]
    harm = [(c, MAIN_TASKS[c], pf.harmonized_models(c)) for c in COHORTS]
    visual = [("wrap", VISUAL_AMYLOID_TASKS, pf.visual_amyloid_models())]
    labels = {task: label for c in COHORTS for label, task in MAIN_TASKS[c]}
    cuts = sources.main_cuts()

    print("Table 1, Supplementary Tables 1-2")
    t1 = csv(demographics.table1(), "table1")
    per_task = {c: demographics.per_task(c) for c in COHORTS}
    for i, c in enumerate(COHORTS):
        csv(pd.concat([rows.assign(task=t) for t, rows in per_task[c]]),
            f"supplementary_table_{i + 1}")

    print("Tables 2-5, Figure 1")
    t2, t2_tests = pf.table(main, THREE)
    csv(t2, "table2"), csv(t2_tests, "supplementary_table_6")
    t3 = csv(agreement.n_correct_table(main), "table3")
    f1 = csv(agreement.disagreement_table(main), "figure1")
    agreement.draw_disagreements(f1, out / "figure1.png")
    t4, t4_tests = pf.table(main, ALL_FIVE)
    csv(t4, "table4"), csv(t4_tests, "supplementary_table_9")
    t5, _ = pf.table(main, (pf.DEMOGRAPHICS,))
    csv(t5, "table5")

    print("Figure 2, Supplementary Table 10")
    f2, f2_tests = regional.table()
    csv(f2, "figure2"), csv(f2_tests, "supplementary_table_10")
    regional.draw_grid(f2, f2_tests, out / "figure2.png")
    region_cuts = {**sources.regional_cuts("irap", [t for _, t in REGIONAL_TASKS["irap"]]),
                   **sources.regional_cuts("wrap", [t for _, t in REGIONAL_TASKS["wrap"]])}
    region_of = {task: REGIONS[task.removeprefix("pib_").rsplit("_", 1)[0]]
                 for c in COHORTS for _, task in REGIONAL_TASKS[c]}

    print("Supplementary Tables 3-5 (harmonized cognition)")
    st3, st3_tests = pf.table(harm, THREE)
    csv(st3, "supplementary_table_3"), csv(st3_tests, "supplementary_table_3_tests")
    st4 = csv(agreement.n_correct_table(harm), "supplementary_table_4")
    st5, st5_tests = pf.table(harm, WITH_ANY)
    csv(st5, "supplementary_table_5"), csv(st5_tests, "supplementary_table_5_tests")

    print("Supplementary Tables 7-8, Figure 1")
    st7 = csv(agreement.class_n_correct_table(main), "supplementary_table_7")
    sf1 = csv(agreement.disagreement_table(main, per_class=True), "supplementary_figure_1")
    agreement.draw_disagreements(sf1, out / "supplementary_figure_1.png")
    st8, st8_tests = pf.table(visual, ALL_FIVE)
    csv(st8, "supplementary_table_8"), csv(st8_tests, "supplementary_table_8_tests")

    print("Supplementary Tables 11-12, Figure 3")
    aat, kappa, n_labels = annotation_test.table()
    csv(aat.drop(columns="key"), "supplementary_table_11")
    desc, prev, n_obs = feature_summary.tables()
    csv(desc, "supplementary_table_12"), csv(prev, "supplementary_figure_3")
    feature_summary.draw_prevalence(prev, out / "supplementary_figure_3.png")

    print("Supplementary Tables 13-16")
    metric_tables = {}
    for i, metric in enumerate(("precision", "recall", "auc_roc", "auc_pr")):
        m, t = pf.table(main, ALL_FIVE, metric)
        metric_tables[metric] = (m, t)
        csv(m, f"supplementary_table_{13 + i}"), csv(t, f"supplementary_table_{13 + i}_tests")

    # --- tables.docx ---
    doc = D.new_document()
    D.page(doc, "Table 1")
    D.table1(doc, t1)
    D.page(doc, "Table 2")
    D.score_table(doc, t2, t2_tests, THREE, cuts)
    D.page(doc, "Table 3")
    D.n_correct_table(doc, t3, agreement.N_CORRECT)
    D.page(doc, "Figure 1")
    D.figure(doc, out / "figure1.png")
    D.page(doc, "Table 4")
    D.score_table(doc, t4, t4_tests, ALL_FIVE, cuts)
    D.page(doc, "Table 5")
    D.score_table(doc, t5, t5.iloc[:0], (pf.DEMOGRAPHICS,), cuts)
    D.landscape_page(doc, "Figure 2")
    D.figure(doc, out / "figure2.png", width=D.LANDSCAPE_WIDTH)
    doc.save(out / "tables.docx")

    # --- supplementary.docx ---
    doc = D.new_document()
    for i, c in enumerate(COHORTS):
        _item(doc, f"ST{i + 1}")
        D.demographics_per_task(doc, c.upper(), per_task[c], labels, cuts)
        _legend(doc, f"ST{i + 1}")
    _item(doc, "ST3")
    D.score_table(doc, st3, st3_tests, THREE, cuts)
    _legend(doc, "ST3")
    _item(doc, "ST4")
    D.n_correct_table(doc, st4, agreement.N_CORRECT)
    _legend(doc, "ST4")
    _item(doc, "ST5")
    D.score_table(doc, st5, st5_tests, WITH_ANY, cuts)
    _legend(doc, "ST5")
    _item(doc, "ST6")
    D.tests_table(doc, t2_tests, cuts)
    _legend(doc, "ST6", reps=_reps(t2_tests))
    _item(doc, "ST7")
    D.class_n_correct_table(doc, st7, agreement.N_CORRECT)
    _legend(doc, "ST7")
    _item(doc, "ST8")
    D.score_table(doc, st8, st8_tests, ALL_FIVE, cuts)
    _legend(doc, "ST8")
    _item(doc, "ST9")
    D.tests_table(doc, t4_tests, cuts)
    _legend(doc, "ST9", reps=_reps(t4_tests))
    _item(doc, "ST10")
    D.tests_table(doc, f2_tests, region_cuts, region_of)
    _legend(doc, "ST10", reps=_reps(f2_tests))
    _item(doc, "ST11")
    D.annotation_test_table(doc, aat, annotation_test.EPSILON, annotation_test.FAILED_FEATURE)
    _legend(doc, "ST11", n=n_labels, kappa=kappa, eps=annotation_test.EPSILON,
            q=annotation_test.FDR_Q)
    _item(doc, "ST12")
    D.descriptives_table(doc, desc, n_obs, feature_summary.fmt3)
    _legend(doc, "ST12", **n_obs)
    for i, metric in enumerate(("precision", "recall", "auc_roc", "auc_pr")):
        m, t = metric_tables[metric]
        _item(doc, f"ST{13 + i}")
        D.score_table(doc, m, t, ALL_FIVE, cuts, metric=pf.METRIC_NAMES[metric],
                      header=pf.METRIC_NAMES[metric])
        _legend(doc, f"ST{13 + i}")
    _item(doc, "SF1")
    D.figure(doc, out / "supplementary_figure_1.png")
    _legend(doc, "SF1")
    if P.COOKIE_THEFT_IMAGE:
        _item(doc, "SF2")
        D.figure(doc, Path(P.COOKIE_THEFT_IMAGE))
        _legend(doc, "SF2")
    _item(doc, "SF3")
    D.figure(doc, out / "supplementary_figure_3.png")
    _legend(doc, "SF3", **n_obs)
    doc.save(out / "supplementary.docx")
    write_sources(out)


def write_sources(out: Path) -> None:
    runs = sorted({p.parent for p in sources.READ if p.is_relative_to(sources.RUNS_DIR)})
    inputs = [p for p in sources.READ if not p.is_relative_to(sources.RUNS_DIR)]
    lines = [f"Built {date.today().isoformat()} by python -m src.outputs.make_all", "",
             "Runs (predictions read):", *(f"  {r}" for r in runs), "",
             "Input files:", *(f"  {p}" for p in inputs), "",
             "Files:",
             "  tables.docx           Tables 1-5, Figures 1-2",
             "  supplementary.docx    Supplementary Tables 1-16, Figures 1-3",
             "  <item>.csv            the numbers behind each table and figure, full precision",
             "  *_tests.csv           the paired t-tests behind a table's asterisks",
             "  figure*.png, supplementary_figure_*.png",
             ""]
    (out / "SOURCES.txt").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs_dir", type=Path, default=P.RUNS_DIR,
                    help="the runs' directory (default: data_paths.RUNS_DIR)")
    ap.add_argument("--out_dir", type=Path, default=P.PAPER_DIR,
                    help="where the outputs go (default: data_paths.PAPER_DIR)")
    args = ap.parse_args()
    sources.RUNS_DIR = args.runs_dir
    build(args.out_dir)
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
