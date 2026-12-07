"""The two Word documents: the main tables and figures, and the supplementary
ones, each supplementary item under its title and over its legend."""
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Twips

from src.outputs import stats as st
from src.outputs import style

#: A4 portrait with 1.25" side margins.
PAGE_WIDTH, PAGE_HEIGHT = Twips(11906), Twips(16838)
MARGIN = Twips(1800)
TEXT_WIDTH = PAGE_WIDTH - 2 * MARGIN
LANDSCAPE_WIDTH = PAGE_HEIGHT - 2 * MARGIN
CELL_PAD = Pt(3)
NBSP = " "
CI_HEADER = "[95% CI]"


def keep(text: str) -> str:
    """*text* that Word may not break across lines."""
    return text.replace(" ", NBSP)


def sig4(x: float) -> float:
    """Test statistics and q values are reported to four significant figures."""
    return float(f"{x:.4g}")


def num(x: float, decimals: int) -> str:
    """*x* to *decimals* places, unless that would print a nonzero value as all
    zeros: then to two significant digits (0.000499 -> 0.00050)."""
    if x != 0 and np.isfinite(x) and round(x, decimals) == 0:
        return f"{x:.{max(decimals, 1 - int(np.floor(np.log10(abs(x)))))}f}"
    return f"{x:.{decimals}f}"


def p_text(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# --- Document and cell primitives -------------------------------------------------
def new_document():
    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.PORTRAIT
    sec.page_width, sec.page_height = PAGE_WIDTH, PAGE_HEIGHT
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, MARGIN)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = style.WORD_FONT, Pt(style.WORD_FS)
    return doc


def paragraph(doc, text: str, bold: bool = False) -> None:
    for line in text.split("\n"):
        run = doc.add_paragraph().add_run(line)
        run.bold = bold
        run.font.name = style.WORD_FONT
        run.font.size = Pt(style.WORD_FS)


def page(doc, title: str) -> None:
    """Starts a page (unless the document is empty) with *title* in bold."""
    if doc.paragraphs:
        doc.add_page_break()
    paragraph(doc, title, bold=True)


def landscape_page(doc, title: str) -> None:
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = PAGE_HEIGHT, PAGE_WIDTH
    paragraph(doc, title, bold=True)


def figure(doc, path: Path, width=TEXT_WIDTH) -> None:
    doc.add_picture(str(path), width=width)
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


def shade(cell, hex_color: str) -> None:
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color.lstrip("#"))
    cell._tc.get_or_add_tcPr().append(shd)


def write(cell, text: str, bold: bool = False, sup: str = "", left: bool = False) -> None:
    para = cell.paragraphs[0]
    para.alignment = WD_ALIGN_PARAGRAPH.LEFT if left else WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.line_spacing = 1.0
    para.paragraph_format.space_before = para.paragraph_format.space_after = CELL_PAD
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for part, is_sup in ((text, False), (sup, True)):
        if part:
            run = para.add_run(part)
            run.bold = bold
            run.font.superscript = is_sup
            run.font.name = style.WORD_FONT
            run.font.size = Pt(style.WORD_FS)


def new_table(doc, headers: list[str], header_colors: dict | None = None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for i, (cell, text) in enumerate(zip(table.rows[0].cells, headers)):
        write(cell, text, bold=True)
        shade(cell, (header_colors or {}).get(i, style.HEADER_BG))
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    table.rows[0]._tr.get_or_add_trPr().append(repeat)
    return table


def set_widths(table, weights: list[float], text_width=TEXT_WIDTH) -> None:
    """Column widths in proportion to *weights*, the table spanning the text width."""
    widths = [int(text_width * w / sum(weights)) for w in weights]
    for row in table.rows:
        for cell, w in zip(row.cells, widths):
            cell.width = w


class Merger:
    """Merges equal consecutive cells of one column (Cohort, Task, ...)."""

    def __init__(self, shade_cohort: bool = False):
        self.first, self.key, self.shade_cohort = None, None, shade_cohort

    def put(self, cell, key, text: str) -> None:
        if key == self.key:
            self.first.merge(cell)
        else:
            self.key, self.first = key, cell
            write(cell, text, bold=True)
        if self.shade_cohort:
            shade(cell, style.COHORT_CELL_COLOR[key])


def task_text(label: str, cuts: dict, task: str) -> str:
    """The task's name on one line, its cut point on the next."""
    return f"{keep(label)}\n({keep(cuts[task])})" if task in cuts else keep(label)


# --- Tables ---------------------------------------------------------------------------
def table1(doc, demo: pd.DataFrame) -> None:
    t = new_table(doc, ["Variable", "IRAP", "WRAP", f"Statistic{NBSP}(df)", "p"],
                  {1: style.COHORT_CELL_COLOR["IRAP"], 2: style.COHORT_CELL_COLOR["WRAP"]})
    for _, r in demo.iterrows():
        bold = bool(r["p_value"] < 0.05)
        cells = t.add_row().cells
        for i, (cell, text) in enumerate(zip(cells, [r["Variable"], keep(r["IRAP"]),
                                                     keep(r["WRAP"]), keep(r["Statistic"]),
                                                     keep(r["p"])])):
            write(cell, text, bold=bold, left=i == 0)
    set_widths(t, [3.2, 1.4, 1.4, 1.6, 1.0])


def demographics_per_task(doc, cohort: str, blocks: list, labels: dict, cuts: dict) -> None:
    t = new_table(doc, ["Cohort", "Task", "Variable", "Positive", "Negative",
                        f"Statistic{NBSP}(df)", "p"])
    cohort_cell, task_cell = Merger(shade_cohort=True), Merger()
    for task, rows in blocks:
        for _, r in rows.iterrows():
            bold = bool(r["p_value"] < 0.05)
            cells = t.add_row().cells
            cohort_cell.put(cells[0], cohort, cohort)
            task_cell.put(cells[1], task, f"{labels[task]}\n({keep(cuts[task])})"
                          if task in cuts else labels[task])
            for i, (cell, text) in enumerate(zip(cells[2:], [
                    r["Variable"], keep(r["Positive"]), keep(r["Negative"]),
                    keep(r["Statistic"]), keep(r["p"])])):
                write(cell, text, bold=bold, left=i == 0)
    set_widths(t, [0.9, 1.1, 3.4, 1.3, 1.3, 1.6, 0.9])


def score_table(doc, metrics: pd.DataFrame, tests: pd.DataFrame, columns: tuple, cuts: dict,
                metric: str = "F1", header: str = "") -> None:
    """Mean [95% CI] per column; the task's best column bold, stars on the others
    from their q against it. *header* names the measure in every column header."""
    t = new_table(doc, ["Cohort", "Task", *(f"{c} {header}\n{CI_HEADER}" if header
                                             else f"{c}\n{CI_HEADER}" for c in columns)])
    q = {(r.Cohort, r.task, r.B): sig4(r.q) for r in tests.itertuples()}
    best = {(r.Cohort, r.task): r.A for r in tests.itertuples()}
    cohort_cell = Merger(shade_cohort=True)
    for _, r in metrics.iterrows():
        cells = t.add_row().cells
        cohort_cell.put(cells[0], r["Cohort"], r["Cohort"])
        write(cells[1], task_text(r["Task"], cuts, r["task"]), bold=True)
        for cell, c in zip(cells[2:], columns):
            is_best = c == best.get((r["Cohort"], r["task"]))
            marks = "" if is_best else st.stars(q.get((r["Cohort"], r["task"], c), 1.0))
            write(cell, num(r[f'{c} {metric}'], 3), bold=is_best, sup=marks)
            write(cell, f"\n[{num(r[f'{c} {metric} CI low'], 2)},{NBSP}"
                        f"{num(r[f'{c} {metric} CI high'], 2)}]", bold=is_best)
    set_widths(t, [0.9, 1.5] + [1.75] * len(columns))


def n_correct_table(doc, table: pd.DataFrame, columns: tuple) -> None:
    """Table 3 / ST4: each row rounded together, so it sums to 100%."""
    t = new_table(doc, ["Cohort", "Task", *columns])
    cohort_cell = Merger(shade_cohort=True)
    for _, r in table.iterrows():
        cells = t.add_row().cells
        cohort_cell.put(cells[0], r["Cohort"], r["Cohort"])
        write(cells[1], keep(r["Task"]), bold=True)
        for cell, pct in zip(cells[2:], st.split_percents([r[c] for c in columns])):
            write(cell, f"{pct:.1f}%")
    set_widths(t, [0.9, 1.5] + [1.6] * len(columns))


def class_n_correct_table(doc, table: pd.DataFrame, columns: tuple) -> None:
    """ST7: a task's eight cells rounded together, so they sum to 100%."""
    t = new_table(doc, ["Cohort", "Task", "Class", *columns])
    cohort_cell, task_cell = Merger(shade_cohort=True), Merger()
    for (cohort, task), rows in table.groupby(["Cohort", "Task"], sort=False):
        flat = st.split_percents([r[c] for _, r in rows.iterrows() for c in columns])
        for k, (_, r) in enumerate(rows.iterrows()):
            cells = t.add_row().cells
            cohort_cell.put(cells[0], cohort, cohort)
            task_cell.put(cells[1], (cohort, task), keep(task))
            write(cells[2], r["Class"])
            for cell, pct in zip(cells[3:], flat[len(columns) * k:len(columns) * (k + 1)]):
                write(cell, f"{pct:.1f}%")
    set_widths(t, [0.9, 1.5, 1.1] + [1.6] * len(columns))


def tests_table(doc, tests: pd.DataFrame, cuts: dict, regions: dict | None = None) -> None:
    """One row per comparison: the bold column (A) against another (B), t (df)
    and the BH q. *regions* (task -> region name) adds a Region column; the
    Task cell is then the quartile alone."""
    t = new_table(doc, ["Cohort", *(["Region"] if regions else []), "Task", "Comparison",
                        f"t{NBSP}(df)", "q"])
    cohort_cell, region_cell, task_cell = Merger(shade_cohort=True), Merger(), Merger()
    for _, r in tests.iterrows():
        cells = t.add_row().cells
        cohort_cell.put(cells[0], r["Cohort"], r["Cohort"])
        rest = cells[1:]
        label = r["Task"]
        if regions:
            region = regions[r["task"]]
            region_cell.put(rest[0], (r["Cohort"], region), region)
            label = label[len(region) + 1:]
            rest = rest[1:]
        task_cell.put(rest[0], (r["Cohort"], r["task"]), task_text(label, cuts, r["task"]))
        write(rest[1], f"{r['A']} vs {r['B']}")
        write(rest[2], keep(f"{sig4(r['t']):.2f} ({int(r['df'])})"))
        write(rest[3], p_text(sig4(r["q"])))
    set_widths(t, [0.9, *([1.2] if regions else []), 1.5, 2.4, 1.3, 0.9])


def annotation_test_table(doc, res: pd.DataFrame, epsilon: float, failed: str) -> None:
    t = new_table(doc, ["Category", "Feature", "Advantage probability ρ", "Winning rate ω",
                        f"Result\n{keep(f'(ε = {epsilon})')}"])
    category_cell = Merger()
    for _, r in res.iterrows():
        cells = t.add_row().cells
        category_cell.put(cells[0], r["Category"], r["Category"])
        bold = r["key"] == failed
        write(cells[1], r["Feature"], bold=bold, left=True)
        for cell, text in zip(cells[2:], [f"{r['rho']:.2f}", f"{r['omega']:.2f}",
                                          "Pass" if r["passed"] else "Fail"]):
            write(cell, text, bold=bold)
    cells = t.add_row().cells
    label = cells[0].merge(cells[-2])
    write(label, "Total passed", bold=True, left=True)
    write(cells[-1], f"{int(res['passed'].sum())} / {len(res)}", bold=True)
    set_widths(t, [1.4, 5.5, 1.5, 1.3, 1.1])


def descriptives_table(doc, desc: pd.DataFrame, n: dict, fmt) -> None:
    t = doc.add_table(rows=2, cols=3)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    head = t.cell(0, 0).merge(t.cell(1, 0))
    write(head, "Feature", bold=True)
    shade(head, style.HEADER_BG)
    for i, cohort in enumerate(("IRAP", "WRAP")):
        write(t.cell(0, 1 + i), f"{cohort} (n = {n[cohort.lower()]})", bold=True)
        write(t.cell(1, 1 + i), "Mean (SD)", bold=True)
        for row in (0, 1):
            shade(t.cell(row, 1 + i), style.COHORT_CELL_COLOR[cohort])
    by = desc.set_index(["Cohort", "feature"])
    for feature, name in dict(zip(desc["feature"], desc["Feature"])).items():
        cells = t.add_row().cells
        write(cells[0], name, left=True)
        for i, cohort in enumerate(("IRAP", "WRAP")):
            r = by.loc[(cohort, feature)]
            write(cells[1 + i], keep(f"{fmt(r['Mean'])} ({fmt(r['SD'])})"))
    set_widths(t, [2.4, 1.6, 1.6])
