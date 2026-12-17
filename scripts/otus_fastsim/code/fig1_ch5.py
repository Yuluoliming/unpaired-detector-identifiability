#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""FIG1 chapter 5: anchors and the embedding method (P3 preparation).

Reads existing JSON / CSV / NPZ only.  No training, no evaluation, no sampling
of any network, no new physics: the only arithmetic is rebinning and simple
quantiles of arrays that already exist on disk.
"""

from __future__ import annotations

import csv
import math
import os
import re
import sys
import textwrap
import time
from pathlib import Path

sys.dont_write_bytecode = True
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import numpy as np                                    # noqa: E402
import matplotlib                                     # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.lines import Line2D                   # noqa: E402
from matplotlib.patches import (FancyArrowPatch,      # noqa: E402
                                FancyBboxPatch, Patch)

import fig1_common as f1                              # noqa: E402
from otus_fastsim.anchors import fit as AF            # noqa: E402

f1.limit_threads(2)

# --------------------------------------------------------------------------- #
# constants shared by the chapter
# --------------------------------------------------------------------------- #
PDG = {"jpsi": 3096.900, "psi2s": 3686.097, "ups1s": 9460.300, "z": 91187.600}  # MeV
RES_LAB = {"jpsi": r"J/$\psi$", "psi2s": r"$\psi$(2S)",
           "ups1s": r"$\Upsilon$(1S)", "z": "Z"}
REGIONS = ("jpsi", "psi2s", "ups1s", "z")
ETA_BINS = [(0.0, 0.6), (0.6, 1.2), (1.2, 1.8), (1.8, 2.4)]
PT_BINS = {0: (3.5, 5.0), 1: (5.0, 8.0), 2: (8.0, 15.0),
           3: (15.0, 40.0), 4: (40.0, 200.0)}
CSV_OF = {r: "D:/otus_program_data/otus_fastsim/anchors/anchors_v2_%s.csv" % r for r in REGIONS}
GAMMA_Z = 0.5 * float(AF.NATURAL_WIDTH["z"])          # 1.2476 GeV (D51)

# fit parameters / histograms used by 5_02
ONIA = None
U4 = None
HIST = None


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def read_rows(relpath):
    with open(f1.ROOT / relpath, "r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def as_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def as_bool(v):
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("true", "1", "yes")


def rebin_sum(v, factor):
    n = (len(v) // factor) * factor
    return np.asarray(v[:n], dtype=float).reshape(-1, factor).sum(axis=1)


def rebin_mean(v, factor):
    n = (len(v) // factor) * factor
    return np.asarray(v[:n], dtype=float).reshape(-1, factor).mean(axis=1)


def nice_ceil(x):
    """Round an axis limit up to a readable number."""
    if not np.isfinite(x) or x <= 0:
        return 1.0
    p = 10.0 ** math.floor(math.log10(x))
    for m in (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        if m * p >= x * 0.999:
            return m * p
    return 10.0 * p


def med(v):
    v = [x for x in v if np.isfinite(x)]
    return float(np.median(v)) if v else float("nan")


def fmt_range(vals, nd=2, suffix=""):
    v = [x for x in vals if np.isfinite(x)]
    if not v:
        return "--"
    lo, hi = min(v), max(v)
    if abs(hi - lo) < 0.5 * 10 ** (-nd):
        return ("%." + str(nd) + "f") % lo + suffix
    return ("%." + str(nd) + "f") % lo + " ... " + ("%." + str(nd) + "f") % hi + suffix


def label_ranges(cell_label):
    m = re.match(r"e(\d)_p(\d)", str(cell_label))
    if not m:
        return None, None
    ieta, ipt = int(m.group(1)), int(m.group(2))
    return ETA_BINS[ieta], PT_BINS[ipt]


def bin_label_units(width_gev):
    if width_gev >= 0.1:
        return "Pairs / (%.1f GeV)" % width_gev
    return "Pairs / (%.0f MeV)" % (width_gev * 1000.0)


# --------------------------------------------------------------------------- #
# 5_01  schematic of the embedding method (D41)
# --------------------------------------------------------------------------- #
def _wrap_measured(ax, s, fontsize, max_in, weight="normal", max_lines=6):
    """Wrap s so the rendered width stays below max_in inches."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for wch in range(78, 8, -1):
        cand = textwrap.fill(s, wch)
        probe = ax.text(0.5, 0.5, cand, fontsize=fontsize, fontweight=weight)
        e = probe.get_window_extent(renderer=r)
        probe.remove()
        if e.width / fig.dpi <= max_in and cand.count("\n") + 1 <= max_lines:
            return cand
    print("[warn] schematic text too wide: %r" % s[:48])
    return textwrap.fill(s, 12)


def _fit_text(ax, x, y, s, fontsize, max_in, ha="center", va="top",
              weight="normal", max_lines=6, **kw):
    """Place text wrapped to max_in inches; keep it out of constrained layout.

    Text artists are excluded from the constrained-layout computation, otherwise
    a single long line shrinks the whole axes (seen in matplotlib 3.10).
    """
    wrapped = _wrap_measured(ax, s, fontsize, max_in, weight, max_lines)
    ls = kw.pop("linespacing", 1.35)
    t = ax.text(x, y, wrapped, ha=ha, va=va, fontsize=fontsize,
                fontweight=weight, linespacing=ls, **kw)
    t.set_in_layout(False)
    return t


def _schem_box(ax, x, y, w, h, title, body, fc="#EAF2FB", ec="#1F5FA8"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.004,rounding_size=0.010",
                                linewidth=1.2, edgecolor=ec, facecolor=fc, zorder=2))
    w_in = w * ax.figure.get_size_inches()[0] * 0.99
    _fit_text(ax, x + w / 2.0, y + h - 0.018, title, 11.5, w_in - 0.16,
              weight="bold", color="#123A63", max_lines=1, zorder=3)
    _fit_text(ax, x + w / 2.0, y + h - 0.075, body, 11.0, w_in - 0.24,
              color="#1A1A1A", max_lines=4, zorder=3)


def _schem_arrow(ax, p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=15,
                                 linewidth=1.5, color="#444444",
                                 shrinkA=0, shrinkB=0, zorder=4))


def item_5_01():
    f1.begin("5_01", kind="fig",
             title_zh="嵌入法 truth 构造流程示意（无数据）",
             ppt="第 5 章 5.1 锚点与嵌入法",
             note=("D41 规定的 onia truth 嵌入法：从数据取每个锚点格峰窗内的 μ 对，"
                   "边带事例取负权重做边带减除；用 dimuon_anchor 的 rebuild_at_mass_4vec "
                   "在对的静止系把 |p*| 缩放到 m_PDG 并保留数据的衰变角；按 fsr_v2 的辐射核加 FSR"
                   "（两个 μ 取自同一个 Pythia 事例）；每个 truth 对过 K_sim∘T_θ 抽样 N_os 次"
                   "（名义 50），折叠后施加与数据相同的单 μ 选择与拟合。示意图不含任何数据点。"),
             status_label="方法示意（docs/PLAN_v1.6.md D41），无数据")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.6.md", "D41 (line 85)", "嵌入法五步流程")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.6.md", "D48 (line 92)", "网格外事例丢弃")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.6.md", "D49 (line 96)", "FSR nuisance")
    f1.src("D:/otus_program_data/otus_fastsim/anchors/data_hist_v2.npz", "n_pairs=74,624,201", "数据异号对数（文字引用）")

    fig, ax = f1.figure("full")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    fw_in = fig.get_size_inches()[0]
    fh_in = fig.get_size_inches()[1]

    t0 = ax.text(0.5, 0.985, "Onia truth by embedding (D41, PLAN v1.6)",
                 ha="center", va="top", fontsize=13.5, fontweight="bold",
                 color="#111111")
    t0.set_in_layout(False)

    # snake layout: row 1 left->right, row 2 right->left, then the output box
    w, h = 0.285, 0.250
    xs = (0.025, 0.3575, 0.690)
    y1, y2, y3 = 0.640, 0.330, 0.020
    gap = 0.006

    boxes = [
        (xs[0], y1, "1  Data anchor pairs",
         "2012 DoubleMuParked B+C: opposite-sign dimuon pairs after the single-mu selection (74.6 M)"),
        (xs[1], y1, "2  Peak and sideband",
         "per anchor cell: pairs in the peak window; sidebands enter with weight w = -W_peak/W_sb"),
        (xs[2], y1, "3  rebuild_at_mass_4vec",
         "scale |p*| to m_PDG in the pair rest frame; keep the data decay angles"),
        (xs[2], y2, "4  FSR kernel (fsr_v2)",
         "both muons from one Pythia event; kernel binned in the onia p_T"),
        (xs[1], y2, r"5  $K_{sim}\circ T_\theta$ sampling",
         "N_os = 50 copies of each truth pair, each with weight 1/N_os"),
        (xs[0], y2, "6  Fold, select, fit",
         "same single-mu selection and the same fit as the data (D48)"),
    ]
    for (x, y, ttl, body) in boxes:
        _schem_box(ax, x, y, w, h, ttl, body)

    yc1 = y1 + h / 2.0
    yc2 = y2 + h / 2.0
    _schem_arrow(ax, (xs[0] + w + gap, yc1), (xs[1] - gap, yc1))
    _schem_arrow(ax, (xs[1] + w + gap, yc1), (xs[2] - gap, yc1))
    _schem_arrow(ax, (xs[2] + w / 2.0, y1 - gap), (xs[2] + w / 2.0, y2 + h + gap))
    _schem_arrow(ax, (xs[2] - gap, yc2), (xs[1] + w + gap, yc2))
    _schem_arrow(ax, (xs[1] - gap, yc2), (xs[0] + w + gap, yc2))
    _schem_arrow(ax, (xs[0] + w / 2.0, y2 - gap), (xs[0] + w / 2.0, y3 + h + gap))

    _schem_box(ax, xs[0], y3, w, h, "7  Output per cell",
               "mu, sigma, chi2/ndf -> T_theta fit (D49: FSR as nuisance)",
               fc="#EAF7EE", ec="#1B7B3C")

    # invariants panel, same height as the boxes on its row
    x_inv = xs[1]
    w_inv = xs[2] + w - x_inv
    ax.add_patch(FancyBboxPatch((x_inv, y3), w_inv, h,
                                boxstyle="round,pad=0.004,rounding_size=0.010",
                                linewidth=1.0, edgecolor="#999999",
                                facecolor="#F7F7F7", linestyle="--", zorder=2))
    _fit_text(ax, x_inv + 0.014, y3 + h - 0.018, "Invariants", 11.5,
              w_inv * fw_in - 0.20, ha="left", weight="bold",
              color="#333333", max_lines=1, zorder=3)
    notes = [
        "Mass fixed to m_PDG; no reweighting to the data.",
        "Sidebands carry negative weight; errors from sum(w^2).",
        "Oversampling: 1/N_os per copy; off-grid pairs dropped (D48).",
        "Z: same chain, mass sampled from the fsr_v2 line shape.",
    ]
    max_in = w_inv * fw_in - 0.32
    lines = []
    for n in notes:
        lines.extend("- " + ln for ln in _wrap_measured(ax, n, 11.0, max_in, max_lines=2).split("\n"))
    inv = ax.text(x_inv + 0.014, y3 + h - 0.082, "\n".join(lines), ha="left",
                  va="top", fontsize=11.0, color="#1A1A1A", linespacing=1.35,
                  zorder=3)
    inv.set_in_layout(False)
    print("  5_01 invariants: %d lines, panel height %.2f in"
          % (len(lines), h * fh_in))

    f1.save(fig, "5_01_embedding_method_schematic")


# --------------------------------------------------------------------------- #
# 5_02  fit examples: one central and one forward cell per resonance
# --------------------------------------------------------------------------- #
def _cell_fit(region, cell):
    if region in ("jpsi", "psi2s"):
        c = ONIA["cells"][region][cell]["nominal"]
    elif region == "ups1s":
        c = U4["cells"]["ups1s"][cell]["nominal"]
    else:
        c = U4["cells"][cell]["nominal"]
    return dict(params=c["params"], extra=c["extra"],
                chi2_ndf=float(c["chi2_ndf"]), at_bound=c.get("at_bound") or {})


def _curves(region, fit, x):
    p, ex = fit["params"], fit["extra"]
    x0 = float(np.mean(x))
    if region in ("jpsi", "psi2s"):
        shape = AF.CrystalBall(ex["alpha"], ex["n_shape"], AF.MASSES[region])
        sig = p["A"] * shape(x, p["mu"], p["sigma"])
        bkg = AF.QuadraticBackground(x0)(x, p["b0"], p["b1"], p["b2"])
    elif region == "ups1s":
        bkg = AF.QuadraticBackground(x0)(x, p["b0"], p["b1"], p["b2"])
        sig = np.zeros_like(np.asarray(x, dtype=float))
        for tag, mass in zip(("1S", "2S", "3S"),
                             (AF.MASSES["ups1s"], AF.MASSES["ups2s"], AF.MASSES["ups3s"])):
            shape = AF.CrystalBall(ex["alpha"], ex["n_shape"], mass)
            sig = sig + p["A_" + tag] * shape(
                x, p["mu_1S"] + ex["mass_shifts"][("1S", "2S", "3S").index(tag)],
                p["sigma_1S"] * ex["mass_ratios"][("1S", "2S", "3S").index(tag)])
    else:
        shape = AF.VoigtFixedWidth(GAMMA_Z)
        sig = p["A"] * shape(x, p["mu"], p["sigma"])
        bkg = AF.ExponentialBackground(x0)(x, p["b0"], p["b1"])
    return sig, bkg


def _draw_fit_panel(ax, axp, region, cell, rebin_width, show_legend, col, row_block):
    spec = {"jpsi": ("hist_jpsi", 2.60, 3.55, 0.0005),
            "psi2s": ("hist_psi2s", 3.50, 4.05, 0.0010),
            "ups1s": ("hist_ups", 8.50, 11.00, 0.0010),
            "z": ("hist_z", 70.0, 110.0, 0.02)}[region]
    hname, lo, hi, width = spec
    eta, pt = label_ranges(cell)
    ieta = ETA_BINS.index(eta)
    ipt = [k for k, v in PT_BINS.items() if v == pt][0]
    y = np.asarray(HIST[hname], dtype=float)[ieta * 5 + ipt]
    x = AF.bin_centers(lo, hi, width)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]

    fit = _cell_fit(region, cell)
    sig, bkg = _curves(region, fit, x)
    tot = sig + bkg

    factor = max(1, int(round(rebin_width / width)))
    xr = rebin_mean(x, factor)
    yr = rebin_sum(y, factor)
    tr = rebin_sum(tot, factor)
    sr = rebin_sum(sig, factor)
    br = rebin_sum(bkg, factor)

    p = fit["params"]
    mu0 = float(p["mu"]) if "mu" in p else float(p["mu_1S"])
    s0 = float(p["sigma"]) if "sigma" in p else float(p["sigma_1S"])
    if region == "ups1s":
        v0 = max(mu0 - 5.0 * s0, lo)
        v1 = min(mu0 + 0.95 + 5.0 * s0 * 1.09, hi)
    else:
        v0 = max(mu0 - 8.0 * s0, lo)
        v1 = min(mu0 + 8.0 * s0, hi)
    m = (xr >= v0) & (xr <= v1)
    xd, yd, td, sd, bd = xr[m], yr[m], tr[m], sr[m], br[m]

    ax.errorbar(xd, yd, yerr=np.sqrt(np.maximum(yd, 0.0)), fmt="o", ms=3.2,
                mfc="k", mec="k", ecolor="k", elinewidth=0.8, capsize=0.0,
                zorder=3, label="Data")
    ax.plot(xd, td, "-", color="#333333", lw=1.5, zorder=4, label="Total fit")
    ax.fill_between(xd, 0.0, sd, color="#1F77B4", alpha=0.22, lw=1.0,
                    edgecolor="#1F77B4", zorder=2, label="Signal")
    ax.plot(xd, bd, "--", color="#7F7F7F", lw=1.2, zorder=2, label="Background")

    ax.set_xlim(v0, v1)
    ymax = float(np.nanmax(np.concatenate([yd, td]))) if np.any(np.isfinite(yd)) else 1.0
    ax.set_ylim(0.0, 1.85 * ymax)
    ax.set_ylabel(bin_label_units(rebin_width) if col == 0 else "")

    role = "central" if row_block == 0 else "forward"
    ax.set_title("%s  %s  (%s)\n$|\\eta|$ %.1f-%.1f, $\\bar p_T$ %.0f-%.0f GeV"
                 % (RES_LAB[region], cell, role, eta[0], eta[1], pt[0], pt[1]),
                 fontsize=11)

    if region in ("jpsi", "psi2s"):
        ann = "$\\mu$ = %.2f MeV\n$\\sigma$ = %.2f MeV\n$\\chi^2$/ndf = %.2f" % (
            mu0 * 1000.0, s0 * 1000.0, fit["chi2_ndf"])
    else:
        ann = "$\\mu$ = %.3f GeV\n$\\sigma$ = %.3f GeV\n$\\chi^2$/ndf = %.2f" % (
            mu0, s0, fit["chi2_ndf"])
    ax.text(0.035, 0.975, ann, transform=ax.transAxes, ha="left", va="top",
            fontsize=11, linespacing=1.15)

    with np.errstate(divide="ignore", invalid="ignore"):
        pull = (yd - td) / np.sqrt(np.maximum(td, 1e-9))
    axp.axhline(0.0, color="k", lw=0.8)
    for yy in (-2.0, 2.0):
        axp.axhline(yy, color="#BBBBBB", lw=0.8, ls="--")
    axp.plot(xd, pull, "o", ms=2.8, mfc="k", mec="k")
    axp.set_xlim(v0, v1)
    pmax = max(3.5, 1.12 * float(np.nanmax(np.abs(pull))))
    axp.set_ylim(-pmax, pmax)
    axp.set_xlabel(r"$m_{\mu\mu}$ [GeV]")
    if col == 0:
        axp.set_ylabel("Pull")


def item_5_02():
    global ONIA, U4, HIST
    f1.begin("5_02", kind="fig",
             title_zh="锚点拟合示例：中心格与前向格（4 个共振态）",
             ppt="第 5 章 5.2 锚点拟合",
             note=("每列一种共振态：上两块为该共振的中心格，下两块为最高 |eta| 的前向格。"
                   "黑点为数据（按列重分 bin，误差为泊松），实线为总拟合，蓝色填充为信号分量，"
                   "灰虚线为本底；下方 pull = (data - fit)/sqrt(fit)。曲线由存盘的拟合参数与 "
                   "fit.py 中的同一线形重建（D51：onia 用 Crystal Ball，Z 用固定 PDG 宽度的 Voigt，"
                   "Upsilon 用 1S+2S+3S 联合拟合），不是重新拟合。Z 用 e0_p4/e3_p4：中心格 e0_p3 "
                   "受 p_T 截断影响（见 5_05），不作示例。"),
             status_label="T8a-r V2 拟合参数（onia）/ T8a U4 拟合参数（Upsilon、Z）；Z 格在 T8a-r 复核中")
    ONIA = f1.load_json("D:/otus_program_data/otus_fastsim/anchors/anchors_v2_onia_fits.json",
                        "cells.<region>.<cell>.nominal.params | extra.alpha | extra.n_shape")
    U4 = f1.load_json("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json",
                      "cells.<cell>.nominal.params (z) | cells.ups1s.<cell>.nominal.params")
    HIST = f1.load_npz("D:/otus_program_data/otus_fastsim/anchors/data_hist_v2.npz",
                       "hist_jpsi | hist_psi2s | hist_ups | hist_z [ieta*5+ipt]")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/src/otus_fastsim/anchors/fit.py",
           "CrystalBall | VoigtFixedWidth | QuadraticBackground | ExponentialBackground | bin_centers",
           "曲线线形与 bin 中心定义")

    cells = {"jpsi": ("e0_p1", "e3_p3"), "psi2s": ("e0_p1", "e3_p3"),
             "ups1s": ("e0_p2", "e3_p3"), "z": ("e0_p4", "e3_p4")}
    rebin = {"jpsi": 0.005, "psi2s": 0.005, "ups1s": 0.010, "z": 0.2}

    fig, axes = f1.figure("full", 5, 4,
                          gridspec_kw={"height_ratios": [0.62, 3.1, 1.0, 3.1, 1.0]})
    eng = fig.get_layout_engine()
    if eng is not None:
        eng.set(rect=(0.016, 0.010, 0.958, 1.0))
    for k in range(4):
        axes[0, k].set_axis_off()
    for j, region in enumerate(REGIONS):
        for block in (0, 1):
            ax = axes[1 + 2 * block, j]
            axp = axes[2 + 2 * block, j]
            _draw_fit_panel(ax, axp, region, cells[region][block], rebin[region],
                            show_legend=False, col=j, row_block=block)
    handles = [Line2D([], [], marker="o", ls="none", color="k", ms=4.5, label="Data"),
               Line2D([], [], color="#333333", lw=1.5, label="Total fit"),
               Patch(facecolor="#1F77B4", alpha=0.22, edgecolor="#1F77B4", label="Signal"),
               Line2D([], [], color="#7F7F7F", ls="--", lw=1.2, label="Background")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.997),
               ncol=4, frameon=False, fontsize=11, handlelength=1.5,
               columnspacing=2.4, handletextpad=0.5)
    # the two-line panel titles are wider than the axes; keep enough right
    # margin that the right-most title stays >= 0.02 of the figure width.
    f1.save(fig, "5_02_anchor_fit_examples")


# --------------------------------------------------------------------------- #
# 5_03  heat maps of the new anchor table
# --------------------------------------------------------------------------- #
def _heat_reason(region, row, sigma_ref, lab=""):
    """Return (usable, short_reason) for display in the heat map."""
    if row is None:
        return False, "\u2014"
    # FIG1-r: the Z set is restricted to the six cells of errata E07.
    # e0_p3 (cell = ieta*5 + ipt = 3) is cut by the pbarT cell edge at
    # 94 GeV and must not enter the map; e3_p3 has no peak and stays "np".
    if region == "z":
        cell = int(as_float(row.get("ieta"))) * 5 + int(as_float(row.get("ipt")))
        if cell not in f1.Z_USABLE_CELLS and as_bool(row.get("usable", "True")):
            return False, "excl"
    # FIG1-r: Upsilon(1S) ipt = 1 is background-dominated with an
    # unconstrained sigma (decision memo 3b) -> grey "bg".
    if region == "ups1s" and int(as_float(row.get("ipt"))) == 1:
        return False, "bg"
    if not as_bool(row.get("usable", "True")):
        return False, "np"
    if not as_bool(row.get("converged", "True")):
        return False, "nf"
    sig = as_float(row.get("sigma_MeV"))
    serr = as_float(row.get("sigma_err_MeV"))
    if not np.isfinite(serr):
        return False, "ub"
    if np.isfinite(sigma_ref) and sig > 3.0 * sigma_ref:
        return False, "ub"
    if serr / max(sig, 1e-9) > 0.25:
        return False, "ub"
    atb = str(row.get("at_bound", "") or "").strip()
    if atb:
        peak_idx = {"ups1s": (4,), "z": (2,), "jpsi": (2,), "psi2s": (2,)}[region]
        idx = {int(m) for m in re.findall(r"p(\d+)", atb)}
        if idx & set(peak_idx):
            return False, "ab"
    return True, ""


REV_5_03 = ("5_03 的 Z 只用 6 个可用格（e0_p3 截断、e3_p3 无峰），"
            "Upsilon ipt=1 四格标为不可用（决策备忘录 2a/3b、errata E07/E11）；旧版保留为 _v1")


def item_5_03():
    f1.begin("5_03", kind="fig",
             title_zh="新锚点表热图：峰位偏离 PDG 与高斯宽度",
             ppt="第 5 章 5.3 锚点表（D51）",
             note=("左列：每个锚点格的峰位相对 PDG 质量的偏移 (mu - m_PDG)/m_PDG，"
                   "发散色板以零为中点、每行独立量程；右列：拟合的高斯宽度 sigma。"
                   "行 = |eta| 格（0.0-0.6 ... 1.8-2.4），列 = 平均 p_T 格。灰色格为不可用，格内用短标记："
                   "np = 拟合无峰、ub = sigma 无约束、bg = 本底主导、excl = 排除格、破折号 = 表中无此格；"
                   "星号表示只有本底参数撞界、峰参数正常（该格仍可用）。"
                   "Z 只用 6 个可用格（e0_p3、e3_p3 不用；errata E07/E11）："
                   "e0_p3 的线形被 pbarT 格边界在 94 GeV 截断（>94 GeV 仅 137 对、0.08%），"
                   "峰位 -2.59% 与 chi2/ndf=15.63 为截断所致；e3_p3 无 Z 峰。"
                   "Upsilon(1S) 的 ipt=1 四格本底主导、sigma 无约束，不可用（决策备忘录 3b）。"),
             status_label="D51 新锚点表（T8a-r V2）；Z 6 格、Upsilon ipt=1 不可用（errata E07/E11）",
             revision=REV_5_03)
    tables = {}
    for region in REGIONS:
        tables[region] = {}
        for row in read_rows(CSV_OF[region]):
            lab = row.get("cell") or row.get("label")
            tables[region][str(lab)] = row
        f1.src(CSV_OF[region],
               "mu_MeV | sigma_MeV | sigma_err_MeV | chi2_ndf | usable | at_bound")

    fig, axes = f1.figure("full", 4, 2)
    ipt_cols = {"jpsi": (1, 2, 3, 4), "psi2s": (1, 2, 3, 4),
                "ups1s": (1, 2, 3, 4), "z": (1, 2, 3, 4)}

    cell_texts = []
    for i, region in enumerate(REGIONS):
        rows = tables[region]
        sigs = [as_float(r.get("sigma_MeV")) for r in rows.values()]
        sigma_ref = med(sigs)
        off = np.full((4, 4), np.nan)
        wid = np.full((4, 4), np.nan)
        reasons = np.full((4, 4), "", dtype=object)
        star = np.zeros((4, 4), dtype=bool)
        for ieta in range(4):
            for j, ipt in enumerate(ipt_cols[region]):
                lab = "e%d_p%d" % (ieta, ipt)
                row = rows.get(lab)
                ok, why = _heat_reason(region, row, sigma_ref, lab)
                reasons[ieta, j] = why
                if not ok:
                    continue
                mu = as_float(row.get("mu_MeV"))
                sig = as_float(row.get("sigma_MeV"))
                off[ieta, j] = 100.0 * (mu - PDG[region]) / PDG[region]
                wid[ieta, j] = sig
                if str(row.get("at_bound", "") or "").strip():
                    star[ieta, j] = True

        if region == "z":
            assert reasons[0, 2] == "excl" and reasons[3, 2] == "np", reasons
            assert int(np.isfinite(off).sum()) == 6, off
            assert int(np.isfinite(wid).sum()) == 6, wid
            print("5_03 Z: 6 usable cells; e0_p3=excl, e3_p3=np")
        if region == "ups1s":
            assert all(reasons[ie, 0] == "bg" for ie in range(4)), reasons
            assert int(np.isfinite(off).sum()) == 8, off
            assert int(np.isfinite(wid).sum()) == 8, wid
            print("5_03 Upsilon(1S): ipt=1 cells marked bg; 8 usable cells")

        for k, (mat, cmap_name, unit, fmt) in enumerate(
                ((off, f1.DIVERGING, "offset [%]", "%.2f"),
                 (wid, f1.SEQUENTIAL, r"$\sigma$ [MeV]", "%.1f"))):
            ax = axes[i, k]
            finite = mat[np.isfinite(mat)]
            if cmap_name == f1.DIVERGING:
                vmax = nice_ceil(np.max(np.abs(finite))) if finite.size else 1.0
                vmin = -vmax
            else:
                vmin, vmax = 0.0, nice_ceil(np.max(finite)) if finite.size else 1.0
            cmap = plt.get_cmap(cmap_name).copy()
            cmap.set_bad("#D9D9D9")
            im = ax.imshow(np.ma.masked_invalid(mat), origin="lower", cmap=cmap,
                           vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
            ax.set_xticks(range(4))
            ax.set_xticklabels(["%g-%g" % PT_BINS[p] for p in ipt_cols[region]], fontsize=11)
            ax.set_yticks(range(4))
            ax.set_yticklabels(["%.1f-%.1f" % ETA_BINS[e] for e in range(4)], fontsize=11)
            if i == 3:
                ax.set_xlabel(r"$\bar p_T$ bin [GeV]")
            ax.set_ylabel(r"$|\eta|$ bin")
            unit_txt = "peak offset" if k == 0 else "Gaussian width"
            ax.set_title("%s: %s" % (RES_LAB[region], unit_txt), fontsize=11.5)

            for ieta in range(4):
                for j in range(4):
                    val = mat[ieta, j]
                    if np.isfinite(val):
                        txt = (fmt % val) + ("*" if star[ieta, j] else "")
                        r_, g_, b_, _ = cmap(im.norm(val))
                        lum = 0.299 * r_ + 0.587 * g_ + 0.114 * b_
                        color = "white" if lum < 0.55 else "black"
                    else:
                        txt = reasons[ieta, j] or "\u2014"
                        color = "#4D4D4D"
                    t = ax.text(j, ieta, txt, ha="center", va="center",
                                fontsize=11, color=color)
                    cell_texts.append((ax, j, ieta, t))

            cbar = fig.colorbar(im, ax=ax, fraction=0.055, pad=0.02)
            cbar.ax.tick_params(labelsize=11)
            cbar.set_label(unit, fontsize=11)

    note1 = ("np = no peak; ub = sigma unconstrained (>3x median or NaN); "
             "* = background parameter at a bound;")
    note2 = ("dash = not in table; bg = background-dominated, sigma unconstrained "
             "(Upsilon ipt = 1, unusable);")
    note3 = ("excl = Z e0_p3 excluded: pbarT edge at 94 GeV (137 pairs, 0.08%; "
             "offset -2.59%, chi2/ndf 15.63).")
    notes = (note1, note2, note3)
    assert max(len(s) for s in notes) <= 110, [len(s) for s in notes]
    fig.supxlabel("\n".join(notes), fontsize=11, linespacing=1.30)

    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()
    over = []
    for ax_, j_, ie_, t_ in cell_texts:
        tb = t_.get_window_extent(rnd)
        c0 = ax_.transData.transform((j_ - 0.5, ie_ - 0.5))
        c1 = ax_.transData.transform((j_ + 0.5, ie_ + 0.5))
        x0, x1 = min(c0[0], c1[0]), max(c0[0], c1[0])
        y0, y1 = min(c0[1], c1[1]), max(c0[1], c1[1])
        # horizontal margin 1 px; vertical cells are only ~19 px tall at fig dpi,
        # so only require the glyph box not to cross the cell border.
        if tb.x0 < x0 + 1.0 or tb.x1 > x1 - 1.0 or tb.y0 < y0 - 0.5 or tb.y1 > y1 + 0.5:
            over.append((ax_.get_title(), j_, ie_, t_.get_text()))
    sw = fig._supxlabel.get_window_extent(rnd).width / fig.dpi
    print("5_03 cells=%d overflow=%d supxlabel_width=%.2f in (fig 10.00)"
          % (len(cell_texts), len(over), sw))
    print("5_03 footnote_lines=%d max_chars=%d"
          % (len(notes), max(len(s) for s in notes)))
    if over:
        print("5_03 overflow detail:", over[:8])
    f1.save(fig, "5_03_anchor_table_heatmap")


# --------------------------------------------------------------------------- #
# 5_04  old vs new anchor-fit model
# --------------------------------------------------------------------------- #
OLD = None
OLD_TAGS = None


def _old_problem_tags(row, region):
    tags = []
    if row.get("mu") is None or not np.isfinite(as_float(row.get("mu"))):
        tags.append("not_fitted")
        return tags
    chi = as_float(row.get("chi2_ndf"))
    if np.isfinite(chi) and chi > 5.0:
        tags.append("chi2_ndf>5")
    mu, mue = as_float(row.get("mu")), as_float(row.get("mu_err"))
    if np.isfinite(mu) and np.isfinite(mue) and mue > 0:
        if abs(mu * 1000.0 - PDG[region]) > 3.0 * mue * 1000.0:
            tags.append("mu_runaway")
    if region == "z":
        g = as_float(row.get("gamma"))
        if np.isfinite(g) and g <= 0.0500001:
            tags.append("gamma_lower")
        elif np.isfinite(g) and g >= 24.99:
            tags.append("gamma_upper")
    if not as_bool(row.get("converged", "True")):
        tags.append("not_converged")
    return tags


def _new_problem_tags(row, region, sigma_ref):
    tags = []
    if not as_bool(row.get("usable", "True")):
        tags.append("unusable")
    mu, mue = as_float(row.get("mu_MeV")), as_float(row.get("mu_err_MeV"))
    if np.isfinite(mu) and np.isfinite(mue) and mue > 0:
        if abs(mu - PDG[region]) > 3.0 * mue:
            tags.append("mu_runaway")
    chi = as_float(row.get("chi2_ndf"))
    if np.isfinite(chi) and chi > 5.0:
        tags.append("chi2_ndf>5")
    sig, serr = as_float(row.get("sigma_MeV")), as_float(row.get("sigma_err_MeV"))
    if not np.isfinite(serr) or (np.isfinite(sigma_ref) and sig > 3.0 * sigma_ref):
        tags.append("sigma_unbounded")
    atb = str(row.get("at_bound", "") or "").strip()
    if atb:
        peak_idx = {"ups1s": (4,), "z": (2,), "jpsi": (2,), "psi2s": (2,)}[region]
        idx = {int(m) for m in re.findall(r"p(\d+)", atb)}
        tags.append("peak_at_bound" if (idx & set(peak_idx)) else "bkg_at_bound")
    if not as_bool(row.get("converged", "True")):
        tags.append("not_converged")
    return tags


def _mode_text(counter):
    parts = ["%s x%d" % (k, v) for k, v in sorted(counter.items(), key=lambda kv: -kv[1])]
    return "; ".join(parts) if parts else "none"


def _stats(vals):
    v = [x for x in vals if np.isfinite(x)]
    if not v:
        return float("nan"), float("nan"), float("nan")
    return min(v), float(np.median(v)), max(v)


def item_5_04():
    global OLD, OLD_TAGS
    f1.begin("5_04", kind="tab",
             title_zh="旧/新锚点拟合模型：问题格与 chi2/ndf 范围",
             ppt="第 5 章 5.4 旧表与新表对照",
             note=("逐格对照 dimuon_anchor 旧模型（U4 复现：高斯 + 二次本底，Z 的 Voigt 宽度自由、"
                   "无误差最小二乘）与 D51 新模型（泊松似然；onia 用固定尾参数的 Crystal Ball，"
                   "Z 用固定 PDG 宽度 Voigt，Upsilon 用 1S+2S+3S 联合拟合）。"
                   "问题格判据与 code/t8a_u4_repro.py 一致：chi2/ndf>5、|mu-m_PDG|>3 sigma_mu、"
                   "未收敛、Z 的 gamma 撞界；新模型另计 sigma 无约束与峰参数撞界。"
                   "旧表 20 格含 p_T 3.5-5 GeV（ipt=0），新表的 onia 只有 12 格、Z 8 格（D42/D48），"
                   "故同时给出旧模型在相同格子集上的计数，才是可比的对照。"),
             status_label="旧 = U4 复现的上游锚点表；新 = T8a-r V2 新表，复核中")
    OLD = f1.load_json("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_old_repro.json",
                       "cells.<region>[] | legacy_problem_list.<region>[] | regions.<region>.kind|pdg")
    OLD_TAGS = OLD.get("legacy_problem_list") or {}
    cmpj = f1.load_json("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_old_compare.json",
                        "legacy_problem_tags.<region> | regions.<region>.rows[]")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_u4_repro.py", "problems() lines 206-235", "旧模型问题格判据")
    new_rows = {}
    for region in REGIONS:
        new_rows[region] = read_rows(CSV_OF[region])
        f1.src(CSV_OF[region], "mu_MeV | mu_err_MeV | sigma_MeV | sigma_err_MeV | "
                               "chi2_ndf | usable | at_bound")

    headers = ["Resonance", "Model", "Grid cells", "Fitted", "Problem cells",
               "chi2/ndf min", "chi2/ndf median", "chi2/ndf max",
               "Peak offset [%]", "Main failure modes"]
    rows = []
    for region in REGIONS:
        newgrid_ipt = (3, 4) if region == "z" else (1, 2, 3)
        old_cells = OLD["cells"][region]
        # --- old model, full grid
        for tag, subset in (("old (U4), full grid", None),
                            ("old (U4), same cells as new", newgrid_ipt)):
            sel = [c for c in old_cells
                   if subset is None or int(c.get("ipt", -1)) in subset]
            tags, chi, offs = [], [], []
            for c in sel:
                t = _old_problem_tags(c, region)
                if t:
                    tags.append(t)
                chi.append(as_float(c.get("chi2_ndf")))
                mu = as_float(c.get("mu"))
                if np.isfinite(mu):
                    offs.append(100.0 * (mu * 1000.0 - PDG[region]) / PDG[region])
            cn = {}
            for t in tags:
                for x in t:
                    cn[x] = cn.get(x, 0) + 1
            lo, mid, hi = _stats(chi)
            rows.append([region.upper(), tag, len(sel),
                         sum(1 for c in sel if np.isfinite(as_float(c.get("mu")))),
                         len(tags), round(lo, 2), round(mid, 2), round(hi, 2),
                         fmt_range(offs, 2), _mode_text(cn)])
        # --- new model
        nrows = new_rows[region]
        sigma_ref = med([as_float(r.get("sigma_MeV")) for r in nrows])
        tags, chi, offs = [], [], []
        for r in nrows:
            t = _new_problem_tags(r, region, sigma_ref)
            if t:
                tags.append(t)
            chi.append(as_float(r.get("chi2_ndf")))
            mu = as_float(r.get("mu_MeV"))
            if np.isfinite(mu) and as_bool(r.get("usable", "True")):
                offs.append(100.0 * (mu - PDG[region]) / PDG[region])
        cn = {}
        for t in tags:
            for x in t:
                cn[x] = cn.get(x, 0) + 1
        lo, mid, hi = _stats(chi)
        rows.append([region.upper(), "new (D51)", len(nrows),
                     sum(1 for r in nrows if as_bool(r.get("usable", "True"))),
                     len(tags), round(lo, 2), round(mid, 2), round(hi, 2),
                     fmt_range(offs, 2), _mode_text(cn)])

    caption = ("表 5_04 旧模型（U4 复现）与 D51 新模型的锚点拟合问题格对照。"
               "问题格判据同 code/t8a_u4_repro.py:206-235；新模型的 sigma 无约束指 sigma_err 为 NaN "
               "或 sigma > 3 倍该共振的中位数。旧表 20 格（含 p_T 3.5-5 GeV），新 onia 表 12 格、Z 表 8 格。")
    f1.save_table("5_04_old_vs_new_anchor_fits", headers, rows, caption=caption)


# --------------------------------------------------------------------------- #
# 5_05  the Z cell truncation
# --------------------------------------------------------------------------- #
def item_5_05():
    f1.begin("5_05", kind="fig",
             title_zh="Z 锚点格的 p̄T 截断：e0_p3 与 e0_p4 的对比",
             ppt="第 5 章 5.5 Z 的格截断问题",
             note=("左：|eta|<0.6 的两个 Z 格的质量分布（0.5 GeV 重分，对数纵轴，空 bin 不画）。"
                   "e0_p3（p̄T 15-40 GeV）在 94 GeV 以上只剩 137 对（0.08%），最后一个非零 bin 在 94.72 GeV；"
                   "e0_p4（p̄T 40-200 GeV）一直延伸到 110 GeV。这是 D48 分格规则对中心区 Z 的必然截断："
                   "|eta|<0.6 时 p_T,mu ~ m/2 sin(theta)，m >~ 94 GeV 的对几乎全部落入 p̄T>=40 的格。"
                   "右：同一 |eta|<0.6 区域中 p̄T>=40 的对占该质量段的比例（2 GeV 分箱，二项误差），"
                   "复现 T8a-r 报告 §9.4 的 91.0 / 97.8 / 100%（本次独立复算 90.9 / 97.8 / 100%，"
                   "88-92 GeV 档差 0.1%，源于分箱与样本口径；二项误差小于点标记尺寸）。"
                   "处置（R14）：不删格；V8 的宽度结论只用其余 6 个可用格，e0_p3 不用于宽度判读。"),
             status_label="T8a-r §9.4 发现在案；是否在 T8b 剔除该格留人工决定")
    NPZ = f1.load_npz("D:/otus_program_data/otus_fastsim/anchors/data_hist_v2.npz",
                      "hist_z [ieta*5+ipt] | eta_edges | pt_edges")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a-r_REPORT.md", "§9.4 lines 269-274",
           "Z 格截断的发现、137 对与 91.0/97.8/100% 数字")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.6.md", "D48 (line 92)", "按两 mu 平均 pT 分格，网格外丢弃")

    h = np.asarray(NPZ["hist_z"], dtype=float)
    lo, hi, width = 70.0, 110.0, 0.02
    x = AF.bin_centers(lo, hi, width)
    c3, c4 = h[3], h[4]

    fig, axes = f1.figure("full", 1, 2)
    ax, axr = axes

    factor = int(round(0.5 / width))
    xr = rebin_mean(x, factor)
    y3 = rebin_sum(c3, factor)
    y4 = rebin_sum(c4, factor)
    e3 = np.sqrt(y3)
    e4 = np.sqrt(y4)
    m3 = y3 > 0
    m4 = y4 > 0
    ax.errorbar(xr[m3], y3[m3], yerr=e3[m3], fmt="o", ms=4.0, color="k",
                mfc="k", mec="k", elinewidth=0.9, capsize=0.0,
                label=r"e0_p3: $|\eta|<0.6$, $\bar p_T$ 15-40 GeV")
    ax.errorbar(xr[m4], y4[m4], yerr=e4[m4], fmt="s", ms=4.0, color="#444444",
                mfc="none", mec="#444444", elinewidth=0.9, capsize=0.0,
                label=r"e0_p4: $|\eta|<0.6$, $\bar p_T$ 40-200 GeV")
    ax.set_yscale("log")
    ax.set_xlim(70.0, 110.0)
    ax.set_ylim(0.6, 1.6 * max(np.max(y3), np.max(y4)))
    ax.set_xlabel(r"$m_{\mu\mu}$ [GeV]")
    ax.set_ylabel("Pairs / (0.5 GeV)")
    ax.axvline(94.0, color="#B22222", ls=":", lw=1.4)
    ax.text(94.6, 0.85 * ax.get_ylim()[1], "94 GeV", color="#B22222",
            fontsize=11, ha="left", va="top")
    ax.legend(loc="lower left", fontsize=10.5, labelspacing=0.35)
    ax.text(0.03, 0.97,
            "e0_p3 stops at 94.72 GeV\n137 pairs above 94 GeV (0.08%)",
            transform=ax.transAxes, ha="left", va="top", fontsize=11,
            linespacing=1.35,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.7))
    f1.panel_label(ax, "(a)")

    # fraction with pbar_T >= 40 in |eta| < 0.6
    edges = np.arange(78.0, 110.0 + 1e-9, 2.0)
    ib = np.clip(np.digitize(x, edges) - 1, 0, len(edges) - 2)
    num = np.zeros(len(edges) - 1)
    den = np.zeros(len(edges) - 1)
    for k in range(5):
        hk = h[k]                      # ieta = 0
        np.add.at(num, ib, np.where(np.arange(len(x)) >= 0, hk, 0.0) * (k == 4))
        np.add.at(den, ib, hk)
    frac = np.where(den > 0, num / np.maximum(den, 1.0), np.nan)
    err = np.where(den > 0, np.sqrt(frac * (1.0 - frac) / np.maximum(den, 1.0)), np.nan)
    centers = 0.5 * (edges[:-1] + edges[1:])
    good = np.isfinite(frac) & (den > 200)
    axr.errorbar(centers[good], frac[good], yerr=err[good], fmt="o", ms=5.0,
                 color="k", mfc="k", mec="k", elinewidth=1.0, capsize=2.0)
    axr.set_xlim(78.0, 110.0)
    axr.set_ylim(0.0, 1.12)
    axr.set_xlabel(r"$m_{\mu\mu}$ [GeV]")
    axr.set_ylabel(r"Fraction with $\bar p_T \geq 40$ GeV")
    axr.axvline(94.0, color="#B22222", ls=":", lw=1.4)
    axr.text(0.035, 0.965,
             "88-92 GeV: 90.9%\n92-96 GeV: 97.8%\n96-110 GeV: 100%",
             transform=axr.transAxes, ha="left", va="top", fontsize=11,
             linespacing=1.35, color="#222222")
    f1.panel_label(axr, "(b)")
    f1.save(fig, "5_05_z_cell_truncation")


# --------------------------------------------------------------------------- #
# 5_06  embedding truth statistics per cell
# --------------------------------------------------------------------------- #
def item_5_06():
    f1.begin("5_06", kind="tab",
             title_zh="嵌入 truth 每格统计：峰窗对数、边带对数与 N_eff",
             ppt="第 5 章 5.6 嵌入 truth 统计",
             note=("V6 嵌入 truth 在每个锚点格的统计量：格内对数、峰窗对数（含过采样保留数）、"
                   "边带对数、加权和 sum(w)、sum(w^2) 与有效统计量 N_eff=(sum w)^2/sum w^2。"
                   "jpsi/psi2s/ups1s 用负权重边带减除；Z 不做边带减除（sideband_pairs=0）。"
                   "V6 尚未加 FSR 核（V8 才加）；网格按 D48 丢弃格外的对。"
                   "unconstrained_sigma 的格在 V6 中被标记为不可用、不进 totals；"
                   "Z 的 3 个高统计格按 max_peak_pairs=1e6 抽样（peak_scale 约 0.67），见 Note 列。"),
             status_label="T8a-r V6 嵌入 truth（未加 FSR，V8 加）；复核中")
    v6 = f1.load_json("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V6_embed.json",
                      "regions.<region>.cells.<cell>.nominal | regions.<region>.totals.nominal")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a-r_REPORT.md", "§9 V6 嵌入真值统计", "V6 的口径与 blocked 格")
    f1.src("D:/otus_program_data/otus_fastsim/anchors/data_hist_v2.npz", "n_window_* [ieta*5+ipt]", "格内对数交叉核对")

    headers = ["Resonance", "Cell", "|eta| range", "pbar_T range [GeV]",
               "Pairs in cell", "Peak-window pairs", "Peak kept", "Sideband pairs",
               "sum w", "sum w^2", "N_eff", "Note"]
    rows = []
    for region in REGIONS:
        rr = v6["regions"][region]
        cells = rr["cells"]
        blocked = rr.get("blocked_cells") or {}
        usable = set(rr.get("cells_usable_labels") or [])
        def _cell_order(lab):
            eta, pt = label_ranges(lab)
            return (eta[0] if eta else 9.9, pt[0] if pt else 9.9)

        for lab in sorted(list(cells) + list(blocked), key=_cell_order):
            eta, pt = label_ranges(lab)
            if lab in blocked:
                info = blocked[lab] if isinstance(blocked[lab], dict) else {}
                rows.append([region.upper(), lab,
                             "%.1f-%.1f" % eta if eta else "--",
                             "%.0f-%.0f" % pt if pt else "--",
                             int(info.get("n_pairs_in_cell") or 0),
                             "--", "--", "--", "--", "--", "--",
                             "blocked, excluded from subtotal: %s"
                             % (info.get("reason") or info.get("reason_code") or "unusable")])
                continue
            cd = cells[lab]
            nm = cd["nominal"]
            note = "no sideband subtraction" if region == "z" else ""
            if lab not in usable and not note:
                note = "not in usable cells"
            if int(nm["peak_pairs"]) > int(nm["peak_pairs_kept"]):
                cap = "peak subsample capped at max_peak_pairs (scale %.3f)" % float(nm["peak_scale"])
                note = cap if not note else note + "; " + cap
            rows.append([
                region.upper(), lab,
                "%.1f-%.1f" % eta if eta else "--",
                "%.0f-%.0f" % pt if pt else "--",
                int(cd["n_pairs_in_cell"]), int(nm["peak_pairs"]), int(nm["peak_pairs_kept"]),
                int(nm["sideband_pairs"]), round(float(nm["sum_w"]), 3),
                round(float(nm["sum_w2"]), 3), round(float(nm["n_eff"]), 2), note])
        tot = rr["totals"]["nominal"]
        rows.append([region.upper(), "subtotal (nominal, usable cells)", "--", "--", "--",
                     int(tot["peak_pairs"]), int(tot["peak_pairs_kept"]),
                     int(tot["sideband_pairs"]), round(float(tot["sum_w"]), 3),
                     round(float(tot["sum_w2"]), 3),
                     round(float(tot["n_eff"]), 2),
                     "%d/%d cells usable" % (int(rr["cells_usable"]), int(rr["cells_total"]))])

    caption = ("表 5_06 嵌入 truth（V6）每格的峰窗对数、边带对数与 N_eff = (sum w)^2 / sum w^2。"
               "V6 未加 FSR 核（V8 才加）；边带以负权重扣减，onia 的 sum w < peak kept；Z 不做边带减除。"
               "sigma 无约束（unconstrained_sigma）的格为 blocked，以 -- 列出并注明原因，不进 subtotal。")
    f1.save_table("5_06_embed_truth_per_cell", headers, rows, caption=caption)


# --------------------------------------------------------------------------- #
def main():
    t0 = time.time()
    f1.guard("5_01", item_5_01, title_zh="嵌入法示意", ppt="第 5 章 5.1", kind="fig")
    f1.guard("5_02", item_5_02, title_zh="锚点拟合示例", ppt="第 5 章 5.2", kind="fig")
    f1.guard("5_03", item_5_03, title_zh="新锚点表热图", ppt="第 5 章 5.3", kind="fig")
    f1.guard("5_04", item_5_04, title_zh="旧/新锚点拟合对照", ppt="第 5 章 5.4", kind="tab")
    f1.guard("5_05", item_5_05, title_zh="Z 格截断", ppt="第 5 章 5.5", kind="fig")
    f1.guard("5_06", item_5_06, title_zh="嵌入 truth 每格统计", ppt="第 5 章 5.6", kind="tab")
    print("ch5 done in %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
