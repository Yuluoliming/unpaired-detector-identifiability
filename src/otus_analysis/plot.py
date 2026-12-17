# -*- coding: utf-8 -*-
"""otus_analysis.plot -- the figure style of the paper and the thesis (2026-12-17).

The HSF / mplhep CMS conventions (skill hep-plotting): mplhep CMS style, white background, inward ticks with minor
ticks on all four sides, the Petroff colour-blind-safe palette, x labels at the right and y labels at the top,
frameless legends, and one experiment header per figure or per group of panels.  The values are those of
paper/preread/make_figures.py (restyled the same day), which keeps its own copy.

Headers.  Real data: "CMS Open Data" + "2012 (8 TeV)".  CMS Open Data simulation: "CMS Open Data Simulation" +
"8 TeV".  Never bare "CMS" or "CMS Preliminary".  Figures that are not CMS at all (the Delphes test bench) take a
header of their own through `header(..., kind=("Delphes", "Simulation", "...", False))`.

Only the look is set here: nothing is read, binned or computed.
"""
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import mplhep as hep
from cycler import cycler

# Petroff (2021) colour-blind-safe palette, as adopted by CMS and mplhep
BLUE = "#5790fc"
ORANGE = "#f89c20"
RED = "#e42536"
PURPLE = "#964a8b"
GRAY = "#9c9ca1"
VIOLET = "#7a21dd"
# Petroff 10
P10 = ("#3f90da", "#ffa90e", "#bd1f01", "#94a4a2", "#832db6", "#a96b59", "#e76300", "#b9ac70", "#717581", "#92dadd")
BROWN = P10[5]
SLATE = P10[8]
REF = "0.35"           # reference lines
BAND1 = "0.90"         # +-1 sigma band
SHADE = "0.93"         # light reference region

HDR = {
    "data": ("CMS", "Open Data", "2012 (8 TeV)", True),
    "sim": ("CMS", "Open Data Simulation", "8 TeV", False),
}
HDR_INCH = 0.36            # height reserved above the panels for the header
HDR_FONTSIZE = (14.5, 12.5, 11.5, 10.0)

RC = {
    "font.size": 11.0,
    "axes.labelsize": 12.5,
    "axes.titlesize": 11.5,
    "axes.titlelocation": "left",
    "axes.titlepad": 5.0,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 9.5,
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "legend.labelspacing": 0.35,
    "legend.borderaxespad": 0.5,
    "axes.linewidth": 1.0,
    "xtick.major.size": 5.5,
    "xtick.minor.size": 3.0,
    "ytick.major.size": 5.5,
    "ytick.minor.size": 3.0,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.minor.width": 0.7,
    "ytick.minor.width": 0.7,
    "xtick.major.pad": 4.0,
    "ytick.major.pad": 4.0,
    "lines.linewidth": 1.6,
    "lines.markersize": 4.5,
    "axes.prop_cycle": cycler(color=[BLUE, ORANGE, RED, PURPLE, GRAY, VIOLET]),
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "xaxis.labellocation": "right",
    "yaxis.labellocation": "top",
    "grid.alpha": 0.25,
    "grid.linestyle": ":",
    "axes.grid": False,
}


def use_style():
    """mplhep CMS style with the sizes and colours of the paper."""
    hep.style.use("CMS")
    plt.rcParams.update(RC)


def reserve_header(fig):
    """Keep HDR_INCH free above the panels of a constrained-layout figure."""
    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 1.0 - HDR_INCH / fig.get_figheight()))


def headers(fig, groups, above=()):
    """Freeze the layout, then put one header above each group of panels.

    groups: [(axes, kind), ...] with kind a key of HDR or a tuple (experiment, llabel, rlabel, data); the header
    spans the frames of the axes in the group.  above: extra artists (a figure legend) the headers must clear.
    """
    fig.canvas.draw()
    fig.set_layout_engine("none")
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    tops = [inv.transform_bbox(ax.get_tightbbox(r)).y1 for axes, _ in groups for ax in axes]
    tops += [inv.transform_bbox(a.get_window_extent(r)).y1 for a in above]
    y = max(tops) + 4.0 / 72.0 / fig.get_figheight()
    for axes, kind in groups:
        frames = [inv.transform_bbox(ax.get_window_extent(r)) for ax in axes]
        x0, x1 = min(b.x0 for b in frames), max(b.x1 for b in frames)
        hdr = fig.add_axes((x0, y, x1 - x0, 1e-4))
        hdr.set_axis_off()
        exp, llabel, rlabel, data = HDR[kind] if isinstance(kind, str) else kind
        if exp == "CMS":
            hep.cms.label(ax=hdr, loc=0, llabel=llabel, rlabel=rlabel, data=data, fontsize=HDR_FONTSIZE)
        else:
            hep.label.exp_label(exp=exp, ax=hdr, loc=0, llabel=llabel, rlabel=rlabel, data=data,
                                fontsize=HDR_FONTSIZE)


def categorical(ax, axis="x"):
    """Categorical axis: no minor ticks, major ticks only on the label side."""
    if axis == "x":
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.tick_params(axis="x", which="major", top=False)
    else:
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        ax.tick_params(axis="y", which="major", right=False)


def save(fig, pdf_path=None, png_path=None):
    """Vector PDF (no creation date, so reruns are comparable) and 300 dpi PNG, tight with a 0.06 in pad."""
    if pdf_path:
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06, metadata={"CreationDate": None})
    if png_path:
        fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
