"""House style of every figure in the project (thesis, notebooks, per-run figures).

The thesis is set in abnTeX2 (\\textwidth = 16 cm, Arial 12 pt). Every figure is drawn at its final
size, FULL_WIDTH (16 cm) or HALF_WIDTH (0.48 x 16 cm), in Arial 9 pt, with constrained layout, no
top/right spines, a light horizontal grid, frameless legends, a decimal comma (ABNT) and the house
palette: colour = model family (FAMILY_COLORS) or test-set class (CLASS_COLORS), never both.

Two ways in:
* use_thesis_style() sets the rcParams for a whole notebook (figures drawn in the cells);
* @thesis_figure wraps a figure function so that it looks the same wherever it is called (a
  notebook, a script, a training run that saves per-run figures): it draws under THESIS_RC and puts
  the decimal comma on the numeric axes.
"""

import functools

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

#: Resolution of every saved raster figure (PNG).
DPI = 300

#: Model family -> colour. First three slots of the reference categorical palette (validated
#: all-pairs for colour-vision deficiency in light mode); the classical baselines are a neutral.
FAMILY_COLORS = {
    "qsvdd": "#2a78d6",       # blue
    "qas": "#eb6834",         # orange (TPE search)
    "qas_random": "#1baf7a",  # aqua (random search)
    "classical": "#6f6e69",   # neutral gray
    "reference": "#6f6e69",   # controls (untrained circuit, supervised ceiling): same neutral
}
#: Test-set class -> colour (data and score figures). Red / violet are slots 8 and 7 of the same
#: palette, so no class shares a colour with a model family (blue is QSVDD, not "normal").
#: OKLab dE between them >= 24 under protan / deutan / tritan simulation, 31 for normal vision.
CLASS_COLORS = {"target": "#e34948",    # pneumonia, the class every model trains on
                "anomaly": "#6250d6"}   # normal, the anomaly (y = 1)
CLASS_LS = {"target": "-", "anomaly": (0, (3, 1.5))}   # second encoding: survives grayscale print
INK, INK_2, INK_3 = "#0b0b0b", "#52514e", "#a3a29c"
GRID, BAND = "#e4e3df", "#d9d8d3"
REF_LS = (0, (4, 2))                   # dashed reference line
#: Categorical cycle for series that are not a family or a class (seeds, stages, blocks): the same
#: palette, in its slot order, then neutrals.
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e34948", "#c79a1f", "#2fb5c7",
               "#b34fa3", "#6f6e69", "#a3a29c"]

#: LaTeX text width (abnTeX2, A4, margins 3 cm left / 2 cm right) and the figure widths, in inches.
TEXT_WIDTH_CM = 16.0
FULL_WIDTH = TEXT_WIDTH_CM / 2.54             # \includegraphics[width=\textwidth]
HALF_WIDTH = 0.48 * TEXT_WIDTH_CM / 2.54      # \includegraphics[width=0.48\textwidth]
FONT_PT, LETTER_PT = 9, 10                    # axes, ticks, legend / panel letters (body text: 12 pt)
SMALL_PT = 8                                  # dense annotations (seed numbers, heatmap cells)

THESIS_RC = {
    # concrete names, not "sans-serif": a text stores its family list and resolves it when drawn, so a
    # generic family would turn into the rcParams of whoever saves the figure later (DejaVu)
    "font.family": ["Arial", "DejaVu Sans"],              # DejaVu: bundled fallback (and for missing glyphs)
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial",
    "font.size": FONT_PT, "axes.titlesize": LETTER_PT, "axes.labelsize": FONT_PT,
    "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT,
    "legend.title_fontsize": FONT_PT, "legend.frameon": False, "figure.titlesize": LETTER_PT,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.unicode_minus": True, "axes.formatter.use_mathtext": False,
    "axes.prop_cycle": plt.cycler(color=CATEGORICAL),
    "lines.linewidth": 1.5,
    "figure.constrained_layout.use": True, "figure.dpi": 160,
    "savefig.dpi": DPI, "savefig.bbox": "standard", "savefig.pad_inches": 0,
    "pdf.fonttype": 42, "ps.fonttype": 42,
}


def use_thesis_style():
    """Set the house rcParams (call once in a notebook). Returns the Arial file found; raises if
    matplotlib would silently fall back to another font."""
    from matplotlib import font_manager

    arial = font_manager.findfont("Arial", fallback_to_default=False)
    plt.rcParams.update(THESIS_RC)
    return arial


class CommaFormatter(ScalarFormatter):
    """ScalarFormatter with a decimal comma (ABNT, text in Portuguese)."""

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def comma_axes(fig):
    """Decimal comma on every linear numeric axis of fig (log and categorical axes have no
    decimals and keep their formatter)."""
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            f = axis.get_major_formatter()
            if type(f) is ScalarFormatter:
                axis.set_major_formatter(CommaFormatter())


def fmt_num(x, d=3, sign=False):
    """A number for text inside a figure: d decimals, decimal comma, true minus sign."""
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace(".", ",").replace("-", "−")


def fmt_g(x, d=3):
    """Like f"{x:.{d}g}", with the decimal comma (heatmap cells, p-values)."""
    return f"{x:.{d}g}".replace(".", ",").replace("-", "−")


def thesis_figure(func):
    """Decorator: draw the figure under THESIS_RC and give its numeric axes the decimal comma. The
    returned figure (or the first element of a returned tuple) is drawn once inside the style, so
    tick labels made at draw time also get the house font after the context is left."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with plt.rc_context(THESIS_RC):
            out = func(*args, **kwargs)
            fig = out[0] if isinstance(out, tuple) else out
            if fig is not None:
                comma_axes(fig)
                fig.draw_without_rendering()
        return out

    return wrapper
