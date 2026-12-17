"""Shared plot style, class colours and a figure-saving helper for the report.

Usage:
    from src.plotting import set_style, savefig, CLASS_COLORS, FULL_WIDTH
    set_style()
    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 2.5))
    ...
    savefig(fig, "eda_class_balance")   # writes figures/eda_class_balance.png

GenAI disclosure: this module was written with the help of Claude (Anthropic).
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from .config import CLASS_ORDER, FIGURES_DIR

# --- Figure sizes (inches) ---------------------------------------------------
# The LNCS text block is 122 mm wide (about 4.8 in). Draw figures at their final
# size so the fonts match the report text.
FULL_WIDTH = 4.8
HALF_WIDTH = 2.35

# --- Colours -----------------------------------------------------------------
# The risk classes are ordered, so they use one hue from light to dark instead of
# unrelated colours. These are steps 250 / 450 / 650 of the reference blue scale.
# Checked: lightness decreases steadily (step difference >= 0.17 > 0.06), the
# lightest step has 2.06:1 contrast on white (>= 2:1), and the hue is the same.
CLASS_COLORS = dict(zip(CLASS_ORDER, ["#84b9f3", "#257de0", "#0f4a96"]))

# Default colour for a single series (histograms, bars) that is not split by class.
SERIES_COLOR = "#257de0"

# Categorical colours for unordered series (methods, classifiers), in this FIXED
# order: take slots from the first, never skip or cycle. Slot 1 equals
# SERIES_COLOR. This order passes colour-blind and contrast checks for adjacent
# series; for scatter plots or small multiples, use at most the first three.
CATEGORICAL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
                      "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

# Ink and chart chrome.
INK = "#191919"            # titles, values
INK_SECONDARY = "#666666"  # axis labels, ticks, legend
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

# Diverging map for signed values such as correlations in [-1, 1]: blue to a
# neutral grey midpoint to red. Use it with vmin=-1, vmax=1 so that 0 is grey.
DIVERGING_CMAP = LinearSegmentedColormap.from_list("blue_grey_red", ["#257de0", "#efefef", "#ec4647"])

# Sequential map for magnitudes from 0 upward, light to dark blue (steps 100 to 700).
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list(
    "blues",
    ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)


def set_style() -> None:
    """Apply the project's matplotlib style, so all figures look the same.

    Parameters
    ----------
    None

    Returns
    -------
    None
        The function changes the global ``matplotlib.rcParams``.

    Notes
    -----
    - Call it **once, at the top of each notebook**, before creating any figure.
      Figures created earlier are not restyled.
    - Font sizes (7–9 pt) suit a figure drawn at its final width (``FULL_WIDTH``
      or ``HALF_WIDTH``). If LaTeX scales a figure, its text no longer matches the
      10 pt body text, so create figures at their final size.
    - The default colour cycle has a single colour (``SERIES_COLOR``). Colour by
      class on purpose with ``CLASS_COLORS``.
    - ``savefig.dpi = 300`` gives print-quality PNGs. ``pdf.fonttype = 42`` only
      matters if a figure is ever exported to PDF (the fonts are then embedded).
    """
    mpl.rcParams.update({
        # sizes for printing at LNCS scale
        "figure.figsize": (FULL_WIDTH, 3.0),
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        # chart chrome: light grid, quiet axes
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "legend.frameon": False,
        "text.color": INK,
        # thin lines and marks
        "lines.linewidth": 1.5,
        "patch.linewidth": 0.5,
        "axes.prop_cycle": mpl.cycler(color=[SERIES_COLOR]),
        # embed fonts as TrueType if a figure is ever exported to PDF/PS
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def savefig(fig: plt.Figure, name: str) -> Path:
    """Save a figure as a PNG image in ``figures/`` for the report.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure to save.
    name : str
        The file name without its extension, for example ``"eda_class_balance"``.
        Use the prefix of the notebook it comes from (``eda_``, ``feat_``,
        ``clf_``...) so the files are easy to trace.

    Returns
    -------
    pathlib.Path
        The full path of the saved file, ``figures/<name>.png``.

    Notes
    -----
    - The function creates ``figures/`` if it does not exist, and **overwrites**
      any file with the same name, so re-running a notebook refreshes its figures.
    - Resolution: 300 dpi (``savefig.dpi`` in ``set_style``). That is print
      quality at the figure's final size, so in LaTeX include it at its natural
      width: ``\\includegraphics[width=\\textwidth]{../figures/<name>.png}``
      for a ``FULL_WIDTH`` figure.
    - Only the "Software" tag is written to the PNG metadata, with no date, so
      the same figure always gives the same bytes. Re-running a notebook then
      only shows as a git change when the figure itself changes.
    - ``bbox_inches="tight"`` trims empty margins. The saved image can therefore
      be slightly smaller than ``figsize``.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")   # white background, not transparent
    return path
