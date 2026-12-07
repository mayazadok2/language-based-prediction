"""Fonts and colors of the paper's tables and figures."""
import matplotlib

# --- Figures --------------------------------------------------------------------
#: Times New Roman's metric-compatible clone first, then Times itself.
SERIF_FONTS = ["Nimbus Roman", "Times New Roman", "DejaVu Serif"]
BASE_FS = 10.0     # every label, tick and legend
SMALL_FS = 7.5     # only where BASE_FS does not fit
TEXT_WIDTH_IN = 6.5
LANDSCAPE_WIDTH_IN = 9.0
DPI = 300

#: Cohort tints: figure backgrounds and bars (outlined in black).
COHORT_FIGURE_COLOR = {"irap": "#e4f7fa", "wrap": "#edf9e5"}
#: The six disagreement patterns of Figure 1, keyed (Emb, Cog, Top-down) right.
DISAGREEMENT_COLORS = {
    (True, True, False): "#5B2D8E", (True, False, True): "#118AB2",
    (False, True, True): "#06D6A0", (False, True, False): "#FFD166",
    (True, False, False): "#F78C6B", (False, False, True): "#EF476F",
}
#: Figure 2's bars: each model in its "only this model correct" color of Figure 1.
MODEL_COLORS = {"Class-size prior": "#bdbdbd", "Cog": "#FFD166", "Emb": "#F78C6B",
                "Top-down": "#EF476F", "Any positive": "#3a3a3a"}
#: The prevalence figure's excluded bands.
SCREEN_SHADE, SCREEN_ALPHA = "#4d4d4d", 0.16


def apply() -> None:
    """Set matplotlib's fonts and sizes for a manuscript figure."""
    matplotlib.rcParams["font.family"] = "serif"
    matplotlib.rcParams["font.serif"] = SERIF_FONTS
    matplotlib.rcParams.update({
        "font.size": BASE_FS, "axes.titlesize": BASE_FS, "axes.labelsize": BASE_FS,
        "xtick.labelsize": BASE_FS, "ytick.labelsize": BASE_FS, "legend.fontsize": BASE_FS,
        "figure.titlesize": BASE_FS, "axes.titleweight": "bold", "savefig.dpi": DPI,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def ink_on(hex_color: str) -> str:
    """Black or white, whichever is readable on *hex_color*."""
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.55 else "black"


# --- Word -------------------------------------------------------------------------
WORD_FONT = "Times New Roman"
WORD_FS = 11
HEADER_BG = "#e8e8e8"
#: Cohort tints of the table cells.
COHORT_CELL_COLOR = {"IRAP": "#e3ffff", "WRAP": "#edffd7"}
