"""Shared matplotlib style for the paper figures (HPCA / IEEEtran two-column).

Single source of truth for fonts, palette, line weights, and export. Import and
call once per figure, then draw with the shared palette and save helper:

    import _style; _style.apply()
    fig, ax = plt.subplots(figsize=(_style.COL_W, 2.5))
    ax.bar(x, y, color=_style.PALETTE["blue"], hatch=_style.HATCHES[0])
    _style.hide_spines(ax)
    _style.save_fig(fig, "my_figure")

Conventions are documented in ../figure-style/SKILL.md.
"""
import matplotlib
import matplotlib.pyplot as plt

# ---- figure widths (inches) for the IEEEtran conference two-column format ----
COL_W = 3.3      # single-column figure: \includegraphics[width=\columnwidth]
TEXT_W = 7.16    # full-width figure*:   \includegraphics[width=\textwidth]

# ---- Okabe-Ito colorblind-safe categorical palette (Wong, Nat. Methods 2011) ----
PALETTE = {
    "blue":      "#0072B2",
    "vermilion": "#D55E00",
    "green":     "#009E73",
    "purple":    "#CC79A7",
    "orange":    "#E69F00",
    "sky":       "#56B4E9",
    "yellow":    "#F0E442",
    "grey":      "#999999",
    "black":     "#000000",
}
# Default categorical order, chosen for luminance separation (survives grayscale).
CYCLE = [PALETTE[k] for k in
         ("blue", "vermilion", "green", "purple", "orange", "sky", "yellow")]

# Redundant encoding for black-and-white print: pair every series with a distinct
# line style and (for bars/areas) a distinct hatch, never hue alone.
LINESTYLES = ["-", "--", ":", "-.", (0, (5, 2)), (0, (2, 3))]
HATCHES = ["", "///", "\\\\\\", "xxx", "...", "ooo"]


def tint(color, amount=0.85):
    """Lighten a hex color toward white by ``amount`` in [0, 1] (0.85 = very light
    fill for shaded bands and bar faces). Returns an (r, g, b) tuple."""
    r, g, b = matplotlib.colors.to_rgb(color)
    return tuple(c + (1.0 - c) * amount for c in (r, g, b))


def apply():
    """Install the shared rcParams: serif body matched to the manuscript,
    Type-42 embedded fonts, STIX mathtext, 8 pt base type, thin axes, inward
    ticks, and 600 dpi vector-friendly output."""
    matplotlib.rcParams.update({
        # camera-ready font embedding
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        # serif stack matched to IEEEtran body text (HPCA/ISCA/MICRO convention)
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        # type sizes: base 8 pt to match the ~8 pt caption; floor is 6 pt
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        # thin, print-legible line art
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.2,
        "grid.linewidth": 0.4,
        "grid.color": "#DDDDDD",
        # inward ticks
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        # frameless legends by default
        "legend.frameon": False,
        # colorblind-safe default color cycle
        "axes.prop_cycle": matplotlib.cycler(color=CYCLE),
        # export
        "savefig.dpi": 600,
    })


def hide_spines(ax, top=True, right=True):
    """Remove the top and right spines (the Tufte/Nature convention used across
    the paper). Pass ``right=False`` to keep the right spine for a twin axis."""
    if top:
        ax.spines["top"].set_visible(False)
    if right:
        ax.spines["right"].set_visible(False)


def save_fig(fig, name, outdir=None, preview=True, pad=0.02, close=True):
    """Write ``{name}.pdf`` (vector, 600 dpi) and, when ``preview`` is set, a
    ``{name}_preview.png`` (300 dpi) for quick inspection. Both are cropped tight
    with a small pad. For ``axis("off")`` schematics, keep the data limits snug to
    the drawn content first: ``bbox_inches="tight"`` reserves the full axes
    rectangle, so an over-wide xlim/ylim shows up as blank margin."""
    from pathlib import Path
    base = Path(outdir) if outdir else Path.cwd()
    fig.savefig(base / f"{name}.pdf", bbox_inches="tight", pad_inches=pad)
    if preview:
        fig.savefig(base / f"{name}_preview.png", dpi=300,
                    bbox_inches="tight", pad_inches=pad)
    if close:
        plt.close(fig)
