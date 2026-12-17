"""Reference-style plots, ported from OTUS `utilityFunctions/plot_utils.py`.

Source of truth
---------------
`C:\\Users\\AhrixMarin\\Desktop\\otus_program\\src\\otus\\utilityFunctions\\plot_utils.py`,
`ratioPlotSingle` (line 318) and `ratioPlotDouble` (line 458), which produce the
figures in arXiv:2101.08944. Every number below is copied from that file:

    pltDim = (4, 3);  fig_size = (2*3, 2*4) = (6, 8)
    GridSpec(4, 3, hspace=0.1);  main = gs[0:-1, :];  ratio = gs[-1, :]
    histtype='step', linewidth=1.9
    truth  'black'   solid      model '#00BFFF' dashed
    ratio: gray dashed line at 1, scatter s=15 marker='o' colour '#00BFFF',
           separate errorbar with ls='none'
    ratioErr = ratio * sqrt(1/n2 + 1/n1)
    ylabel size 16, xlabel size 18, legend fontsize 'x-large' loc='upper left'
    GRID OFF on both panels, four black spines, savefig dpi=500

Differences from the original, and why
  * font: 'Arial' falls back to 'DejaVu Sans' when Arial is absent.
  * the statistics text block (W, chi2_R, KS) is optional; the original draws it
    centred in the main panel, which collides with a tall peak.
  * a log-y switch is offered because the mass plots span two decades.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
FIGDIR = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "figures"

# ---- palette and geometry, copied from plot_utils.py ----------------------
C_TRUTH = "black"
C_MODEL = "#00BFFF"      # deep sky blue
C_MODEL2 = "green"
FS_TICK = 14
FS_YLABEL = 16
FS_XLABEL = 18
FS_LEGEND = "x-large"
LW = 1.9
DPI = 500
FIGSIZE = (6.0, 8.0)


def _setup(font: str = "Arial"):
    plt.rcParams["font.family"] = font if font in _fonts() else "DejaVu Sans"
    plt.rcParams["mathtext.fontset"] = "dejavusans"


def _fonts():
    try:
        from matplotlib import font_manager
        return {f.name for f in font_manager.fontManager.ttflist}
    except Exception:  # noqa: BLE001
        return set()


def _style_axes(ax):
    ax.set_facecolor("white")
    ax.grid(False)
    for side in ("bottom", "top", "right", "left"):
        ax.spines[side].set_color("black")
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(labelsize=FS_TICK - 2)


def ratio_plot_single(y_true, y_pred, var_bins, x_range, y_range, ratio_range,
                      axis_name, out_name, label_true=r"Ground truth: data",
                      label_pred="Simulator", stats=None, logy=False,
                      subdir="paper"):
    """Reference single-comparison figure. Returns (path_png, path_pdf, summary)."""
    _setup()
    pltDim = (4, 3)
    fig = plt.figure(figsize=(2 * pltDim[1], 2 * pltDim[0]))
    gs = GridSpec(pltDim[0], pltDim[1], figure=fig, hspace=0.1)
    ax_var = fig.add_subplot(gs[0:-1, :])
    ax_ratio = fig.add_subplot(gs[-1, :])

    n1, _, _ = ax_var.hist(y_true, bins=var_bins, histtype="step",
                           label=label_true, density=False, color=C_TRUTH,
                           linewidth=LW)
    n2, _, _ = ax_var.hist(y_pred, bins=var_bins, histtype="step",
                           label=label_pred, density=False, color=C_MODEL,
                           linewidth=LW, linestyle="dashed")

    nmax = float(np.max([n1.max(), n2.max()]))
    ymax = (1.0 / 0.75) * nmax if not stats else (1.0 / 0.55) * nmax
    if logy:
        ax_var.set_yscale("log")
        ax_var.set_ylim(max(0.7, np.min(np.r_[n1[n1 > 0], n2[n2 > 0]]) * 0.5), ymax)
    else:
        ax_var.set_ylim(y_range[0], ymax)

    # ratio and its error, exactly as in the reference
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(n1 > 0, n2 / np.maximum(n1, 1), np.nan)
        ratio_err = ratio * np.sqrt(1.0 / np.maximum(n2, 1) + 1.0 / np.maximum(n1, 1))
    centers = 0.5 * (np.asarray(var_bins[:-1]) + np.asarray(var_bins[1:]))

    ax_ratio.plot(list(x_range), [1, 1], "--", color="gray", zorder=1)
    ax_ratio.scatter(centers, ratio, s=15, marker="o", color=C_MODEL, zorder=2)
    ax_ratio.errorbar(centers, ratio, yerr=ratio_err, ls="none",
                      color=C_MODEL, zorder=3)

    ax_var.set(ylabel="Counts")
    ax_var.yaxis.label.set_size(FS_YLABEL)
    if not logy:
        ax_var.ticklabel_format(axis="y", style="sci", scilimits=(0, 3),
                                useMathText=True)
    ax_var.set_xlim(*x_range)
    ax_var.set_xticks([])
    _style_axes(ax_var)

    ax_ratio.set(xlabel=axis_name, ylabel="Ratio to truth")
    ax_ratio.yaxis.label.set_size(FS_YLABEL)
    ax_ratio.xaxis.label.set_size(FS_XLABEL)
    ax_ratio.set_xlim(*x_range)
    ax_ratio.set_ylim(*ratio_range)
    ax_ratio.yaxis.set_major_locator(MaxNLocator(5))
    _style_axes(ax_ratio)

    ax_var.legend(fontsize=FS_LEGEND, loc="upper left", facecolor="white")

    if stats:
        Delta, flist = 1.0 / 0.55, np.array([0.75, 0.69, 0.64, 0.58])
        xc = x_range[0] + 0.5 * (x_range[1] - x_range[0])
        for frac, txt in zip(flist, stats):
            ax_var.text(xc, frac * ymax, txt, ha="center", fontsize=14)

    out = FIGDIR / subdir
    out.mkdir(parents=True, exist_ok=True)
    png, pdf = out / f"{out_name}.png", out / f"{out_name}.pdf"
    fig.savefig(png, dpi=DPI, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    ok = np.isfinite(ratio)
    ndf = max(int(ok.sum()) - 1, 1)
    chi2 = float(np.nansum(((ratio[ok] - 1.0) / ratio_err[ok]) ** 2))
    return png, pdf, {"median_ratio": float(np.nanmedian(ratio[ok])),
                      "chi2_ndf": chi2 / ndf, "n_bins": int(ok.sum())}


def ratio_plot_double(y_true, y_a, y_b, var_bins, x_range, y_range, ratio_range,
                      axis_name, out_name, label_a="Model A",
                      label_b="Model B", logy=False, subdir="paper"):
    """Reference double-comparison figure (truth, model A green dotted, model B)."""
    _setup()
    pltDim = (4, 3)
    fig = plt.figure(figsize=(2 * pltDim[1], 2 * pltDim[0]))
    gs = GridSpec(pltDim[0], pltDim[1], figure=fig, hspace=0.1)
    ax_var = fig.add_subplot(gs[0:-1, :])
    ax_ratio = fig.add_subplot(gs[-1, :])

    n1, _, _ = ax_var.hist(y_true, bins=var_bins, histtype="step",
                           label=r"Ground truth: $x$", density=False,
                           color=C_TRUTH, linewidth=LW)
    n2, _, _ = ax_var.hist(y_a, bins=var_bins, histtype="step", label=label_a,
                           density=False, color=C_MODEL2, linewidth=LW,
                           linestyle=(0, (1, 1)))
    n3, _, _ = ax_var.hist(y_b, bins=var_bins, histtype="step", label=label_b,
                           density=False, color=C_MODEL, linewidth=LW,
                           linestyle="dashed")
    nmax = float(np.max([n1.max(), n2.max(), n3.max()]))
    if logy:
        ax_var.set_yscale("log")
        pos = np.r_[n1[n1 > 0], n2[n2 > 0], n3[n3 > 0]]
        ax_var.set_ylim(max(0.7, pos.min() * 0.5), (1 / 0.55) * nmax)
    else:
        ax_var.set_ylim(y_range[0], (1 / 0.55) * nmax)

    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(n1 > 0, n2 / np.maximum(n1, 1), np.nan)
        r3 = np.where(n1 > 0, n3 / np.maximum(n1, 1), np.nan)
        e2 = r2 * np.sqrt(1.0 / np.maximum(n2, 1) + 1.0 / np.maximum(n1, 1))
        e3 = r3 * np.sqrt(1.0 / np.maximum(n3, 1) + 1.0 / np.maximum(n1, 1))
    centers = 0.5 * (np.asarray(var_bins[:-1]) + np.asarray(var_bins[1:]))

    ax_ratio.plot(list(x_range), [1, 1], "--", color="gray", zorder=1)
    ax_ratio.scatter(centers, r2, s=15, marker="s", color=C_MODEL2, zorder=2)
    ax_ratio.errorbar(centers, r2, yerr=e2, ls="none", color=C_MODEL2, zorder=3)
    ax_ratio.scatter(centers, r3, s=15, marker="o", color=C_MODEL, zorder=2)
    ax_ratio.errorbar(centers, r3, yerr=e3, ls="none", color=C_MODEL, zorder=3)

    ax_var.set(ylabel="Counts")
    ax_var.yaxis.label.set_size(FS_YLABEL)
    ax_var.set_xlim(*x_range)
    ax_var.set_xticks([])
    _style_axes(ax_var)
    ax_ratio.set(xlabel=axis_name, ylabel="Ratio to truth")
    ax_ratio.yaxis.label.set_size(FS_YLABEL)
    ax_ratio.xaxis.label.set_size(FS_XLABEL)
    ax_ratio.set_xlim(*x_range)
    ax_ratio.set_ylim(*ratio_range)
    _style_axes(ax_ratio)
    ax_var.legend(fontsize=FS_LEGEND, loc="upper left", facecolor="white")

    out = FIGDIR / subdir
    out.mkdir(parents=True, exist_ok=True)
    png, pdf = out / f"{out_name}.png", out / f"{out_name}.pdf"
    fig.savefig(png, dpi=DPI, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf
