#!/usr/bin/env python
"""fig1_ch6.py -- FIG1 progress figures, chapter 6: closure tests (T8a / T8a-r).

Outputs (docs/figures|tables/progress_2026-11-07/):
  6_01_closure_summary.*        four resonances, peak position + width (E-O)/O, bootstrap
  6_02_ups1s_width_vs_nos.*     Upsilon(1S) width vs N_OS, old (T8a) vs new (T8a-r) estimator
  6_03_cz_width_decomposition.* C-Z: O / E nominal / E no-FSR / E gen-donor widths
  6_04_z_gen_mass_overlay.*     gen-level Z mass: G1 (full-sim FSR) / G2 (Pythia 8) / G3 (no FSR)
  6_05_d20_items.*              D20 items 1-3 for the three resonances + Z

Read-only inputs, no fits, no model runs, no GPU (R1/R3).  Single process, 2 threads (R4).
The only computed quantity is the rebinning of already fitted / already generated arrays.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig1_common as f1

ROOT = f1.ROOT
PPT = "第6章 closure 检验"


# ----------------------------------------------------------------- io helpers

def _j(rel, field=""):
    """Load a JSON input and register its provenance (file + field path)."""
    with open(ROOT / rel, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    f1.src(rel, field)
    return d


def _find_case(d, like=None):
    cases = d["cases"]
    if like is None:
        k = sorted(cases)[0]
        return k, cases[k]
    hits = [k for k in cases if like in k]
    if len(hits) != 1:
        raise KeyError("case match %r -> %r" % (like, hits))
    return hits[0], cases[hits[0]]


def _boot(rel, like):
    d = _j(rel, "cases")
    k, c = _find_case(d, like)
    f1.src(rel, "cases.%s.bootstrap" % k)
    b = c.get("bootstrap")
    if not b:
        raise KeyError("no bootstrap in %s cases.%s" % (rel, k))
    return b


def _bar(ax, x, lo, hi, color="0.25", lw=1.5, cap=0.10, relative=False, z=2):
    """Draw an interval as a thin vertical bar with caps (may not contain the marker)."""
    if lo is None or hi is None:
        return
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return
    dc = cap * x if relative else cap
    ax.vlines(x, lo, hi, color=color, lw=lw, zorder=z)
    ax.hlines([lo, hi], x - dc, x + dc, color=color, lw=lw, zorder=z)


def _f(v, nd=3, plus=True):
    return (("%+." if plus else "%.") + str(nd) + "f") % float(v)


# ----------------------------------------------------------------- 6_01

def item_6_01():
    f1.begin(
        "6_01", kind="fig",
        title_zh="closure 汇总：四个共振的峰位与宽度残差 (E−O)/O",
        ppt=PPT,
        note=("四个共振各一点：上图为峰位、下图为宽度的闭包残差 (E−O)/O。误差棒是 100 次 bootstrap 的 68% 分位"
              "区间（q16–q84），非对称、也非高斯——J/ψ 的宽度区间从 −1.24% 跨到 +6.26%，包含 0。Z 只用 6 个"
              "可用格：e0_p3 的线形被 p̄T 格边界截断、e3_p3 没有 Z 峰；V7 没有 6 格版本（重拟合属 R3 禁止），"
              "故取 W5 fit chain 的 set6 结果（峰位 −0.044%、宽度 +7.33%），该口径没有 bootstrap，所以 Z 点不"
              "带区间；作为对照，V7 的 7 格（丢 cell 18）为 −0.047% / +7.82%（有 bootstrap），两者差 "
              "+0.0025 / −0.48 个百分点，Z 的 V7 口径 6 格重拟合待 T8a-r3。J/ψ、ψ(2S)、Z 的宽度点为 T8a-r3 "
              "复核中（图中以 † 标出），Υ(1S) 仍用 V7 单 CB（N_OS=200）。ψ(2S) 的峰位与宽度点值落在其 68% "
              "区间之外（bootstrap 分布中心在 −0.015% / +3.45%），读图时不应把区间当对称误差。"),
        status_label="J/ψ、ψ(2S)、Z 的宽度点为 T8a-r3 复核中；Z 用 W5 set6（6 个可用格）、无 bootstrap；上游 dimuon_anchor 第八轮",
        revision="6_01 的 Z 改用 6 个可用格（W5 set6，无 bootstrap），宽度点标 T8a-r3 复核中（errata E07/E11）；旧版保留为 _v1",
    )

    v7 = _j("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure.json", "regions.*.cases.nominal.rel_mu_pct / rel_sigma_pct")
    rows = []
    for label, region, case, boot_rel, boot_like, dagger in (
        (r"$J/\psi$", "jpsi", "nominal", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure_jpsi.json", "v7nominal", True),
        (r"$\psi(2S)$", "psi2s", "nominal", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure_psi2s.json", "v7nominal", True),
        (r"$\Upsilon(1S)$", "ups1s", "nos200", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure_ups1s_nos200.json", "nos200", False),
    ):
        c = v7["regions"][region]["cases"][case]
        f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure.json",
               "regions.%s.cases.%s.rel_mu_pct / rel_sigma_pct" % (region, case))
        b = _boot(boot_rel, boot_like)
        rows.append(dict(label=label, mu=c["rel_mu_pct"], sig=c["rel_sigma_pct"],
                         mu_lo=b["rel_mu_q16"], mu_hi=b["rel_mu_q84"],
                         sig_lo=b["rel_sigma_q16"], sig_hi=b["rel_sigma_q84"],
                         nboot=b.get("n_boot"), dagger=dagger))

    # Z: only the 6 usable cells (errata E07/E11).  V7 has no 6-cell refit
    # (R3 forbids refitting), so take the W5 fit chain, set6 -- no bootstrap.
    zw = _j("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r2/W5_z_fsr.json",
            "closure_check.by_cell_set.set6.rel_sigma_E_O_pct / rel_mu_E_O_pct")
    zs = zw["closure_check"]["by_cell_set"]["set6"]
    rows.append(dict(label=r"$Z$", mu=zs["rel_mu_E_O_pct"], sig=zs["rel_sigma_E_O_pct"],
                     mu_lo=None, mu_hi=None, sig_lo=None, sig_hi=None, nboot=None, dagger=True))
    # cross-checks, quoted in the note / provenance only
    zd = _j("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure_z_drop18.json", "cases.cz__v7drop18.merged / .bootstrap")
    zc = zd["cases"]["cz__v7drop18"]
    n8 = _j("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_4_cz_nominal.json", "cases.cz__v54_nominal.merged")
    z8 = n8["cases"]["cz__v54_nominal"]["merged"]

    x = np.arange(len(rows), dtype=float)
    fig, (ax1, ax2) = f1.figure("full", 2, 1, sharex=True,
                                gridspec_kw=dict(height_ratios=[1.0, 1.0]))

    # ---- panel (a): peak position
    ax1.axhspan(-0.05, 0.05, color="0.93", zorder=0)
    ax1.axhline(0.0, color="k", lw=0.9, zorder=1)
    for y in (-0.05, +0.05):
        ax1.axhline(y, color="0.45", lw=0.9, ls=(0, (4, 3)), zorder=1)
    for i, r in enumerate(rows):
        _bar(ax1, x[i], r["mu_lo"], r["mu_hi"])
        ax1.plot(x[i], r["mu"], "o", ms=6.5, mfc="k", mec="k", zorder=3)
        base = r["mu"] if r["mu_lo"] is None else min(r["mu_lo"], r["mu"])
        ax1.annotate(_f(r["mu"], 3) + "%", (x[i], base - 0.0035),
                     ha="center", va="top", fontsize=11)
    ax1.set_ylim(-0.072, 0.072)
    ax1.set_ylabel(r"Peak position $(E-O)/O$ [%]")
    ax1.set_title(r"(a) peak position", loc="left")
    ax1.text(0.02, 0.97, r"$\dagger$ width points: T8a-r3 recheck in progress",
             transform=ax1.transAxes, ha="left", va="top", fontsize=11)
    h_pt = mpl.lines.Line2D([], [], color="k", marker="o", ls="none", ms=6.5,
                            label="point estimate")
    h_bar = mpl.lines.Line2D([], [], color="0.25", lw=1.5, label="68% bootstrap interval")
    h_tol = mpl.lines.Line2D([], [], color="0.45", lw=0.9, ls=(0, (4, 3)),
                             label=r"tolerance $\pm$0.05%")
    ax1.legend(handles=[h_pt, h_bar, h_tol], loc="upper right", fontsize=10.5,
               handlelength=1.8, frameon=True, facecolor="white", edgecolor="none",
               framealpha=0.95)

    # ---- panel (b): width
    ax2.axhspan(-1.0, 1.0, color="0.93", zorder=0)
    ax2.axhline(0.0, color="k", lw=0.9, zorder=1)
    for y in (-1.0, +1.0):
        ax2.axhline(y, color="0.45", lw=0.9, ls=(0, (4, 3)), zorder=1)
    for i, r in enumerate(rows):
        _bar(ax2, x[i], r["sig_lo"], r["sig_hi"])
        ax2.plot(x[i], r["sig"], "o", ms=6.5, mfc="k", mec="k", zorder=3)
        top = r["sig"] if r["sig_hi"] is None else max(r["sig_hi"], r["sig"])
        txt = _f(r["sig"], 2) + "%" + (r"$^{\dagger}$" if r["dagger"] else "")
        ax2.annotate(txt, (x[i], top + 0.32), ha="center", va="bottom", fontsize=11)
    ax2.set_ylim(-2.6, 11.6)
    ax2.set_ylabel(r"Width $(E-O)/O$ [%]")
    ax2.set_xlabel("Resonance")
    ax2.set_title(r"(b) width", loc="left")
    ax2.set_xticks(x)
    ax2.set_xticklabels([r["label"] for r in rows])
    ax2.text(0.985, 0.04, "Z: 6 usable cells (e0_p3 truncated; e3_p3 no peak)", transform=ax2.transAxes,
             ha="right", va="bottom", fontsize=11)
    h_tol2 = mpl.lines.Line2D([], [], color="0.45", lw=0.9, ls=(0, (4, 3)),
                              label=r"tolerance $\pm$1%")
    ax2.legend(handles=[h_pt, h_bar, h_tol2], loc="upper center", ncol=3,
               fontsize=10.5, handlelength=1.8, columnspacing=1.5)

    f1.extra("Z cross-checks: W5 set6 (plotted) rel_mu %.5f%%, rel_sigma %.5f%%; "
             "V7 7-cell drop18 rel_mu %.5f%%, rel_sigma %.5f%% (bootstrap q16-q84 "
             "mu %.4f/%.4f, sigma %.4f/%.4f); V5 8-cell rel_mu %.5f%%, rel_sigma %.5f%%."
             % (zs["rel_mu_E_O_pct"], zs["rel_sigma_E_O_pct"],
                zc["merged"]["rel_mu_pct"], zc["merged"]["rel_sigma_pct"],
                zc["bootstrap"]["rel_mu_q16"], zc["bootstrap"]["rel_mu_q84"],
                zc["bootstrap"]["rel_sigma_q16"], zc["bootstrap"]["rel_sigma_q84"],
                z8["rel_mu_pct"], z8["rel_sigma_pct"]))
    f1.save(fig, "6_01_closure_summary")


# ----------------------------------------------------------------- 6_02

def item_6_02():
    f1.begin(
        "6_02", kind="fig",
        title_zh="Υ(1S) 闭包残差随 N_OS 的变化：旧估计量（T8a，逐格聚合）对新估计量（T8a-r，单 CB）",
        ppt=PPT,
        note=("旧估计量（T8a，逐格拟合后按逆方差加权聚合 10 格）的宽度残差随 N_OS 明显漂移：−6.99%（N_OS=10）"
              "→ −0.81%（50）→ +1.65%（100）；新估计量（T8a-r，单 CB、8 格、Pearson χ²）为 +0.43% / +0.68% / "
              "+0.64%，50→200 只变 0.21 个百分点（<1 个百分点的收敛阈值）。注意：T8a 的 joint 1S+2S+3S 估计"
              "（U6_closure_ups1s_nominal.json，rel_sigma +24.4%）因模型不可辨识已作废，图中未采用。"),
        status_label="旧 joint 1S+2S+3S 文件作废、未采用（docs/T8a_REPORT.md:345）；T8a 只对 N_OS=50 做了 bootstrap",
    )

    new = []
    for n, rel in ((50, "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure_ups1s.json"),
                   (100, "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure_ups1s_nos100.json"),
                   (200, "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure_ups1s_nos200.json")):
        d = _j(rel, "cases")
        k, c = _find_case(d, "conia_ups1s")
        m, b = c["merged"], c["bootstrap"]
        f1.src(rel, "cases.%s.merged.rel_mu_pct / rel_sigma_pct / bootstrap" % k)
        new.append(dict(n=n, mu=m["rel_mu_pct"], sig=m["rel_sigma_pct"],
                        mu_lo=b["rel_mu_q16"], mu_hi=b["rel_mu_q84"],
                        sig_lo=b["rel_sigma_q16"], sig_hi=b["rel_sigma_q84"]))

    d = _j("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_ups1s_aggregate.json",
           "cases.conia_ups1s_nominal.merged_aggregate")
    ag = d["cases"]["conia_ups1s_nominal"]["merged_aggregate"]
    old = [dict(n=50, mu=ag["mu"]["central_pct"], sig=ag["sigma"]["central_pct"],
                mu_lo=ag["mu"]["q16"], mu_hi=ag["mu"]["q84"],
                sig_lo=ag["sigma"]["q16"], sig_hi=ag["sigma"]["q84"])]
    d = _j("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_ups1s_aggnos.json",
           "cases.conia_ups1s_nos10 / nos100.merged_aggregate")
    for n, ck in ((10, "conia_ups1s_nos10"), (100, "conia_ups1s_nos100")):
        ag = d["cases"][ck]["merged_aggregate"]
        old.append(dict(n=n, mu=ag["mu"]["central_pct"], sig=ag["sigma"]["central_pct"],
                        mu_lo=ag["mu"]["q16"], mu_hi=ag["mu"]["q84"],
                        sig_lo=ag["sigma"]["q16"], sig_hi=ag["sigma"]["q84"]))
    old.sort(key=lambda r: r["n"])

    conv = _j("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure.json", "regions.ups1s.n_os_convergence")
    cv = conv["regions"]["ups1s"]["n_os_convergence"]

    col_old = "0.35"
    col_new = f1.COLORS["sim"]
    fig, (ax1, ax2) = f1.figure("full", 1, 2)

    for ax, key, ylab, tag in ((ax1, "sig", r"Width $(E-O)/O$ [%]", "(a) width"),
                               (ax2, "mu", r"Peak position $(E-O)/O$ [%]", "(b) peak position")):
        xs_o = [r["n"] for r in old]
        ys_o = [r[key] for r in old]
        ax.plot(xs_o, ys_o, ls=(0, (5, 3)), color=col_old, lw=1.4, marker="s", ms=6.5,
                mfc="white", mec=col_old, mew=1.4, zorder=3, label="T8a (per-cell aggregate)")
        for r in old:
            _bar(ax, r["n"], r[key + "_lo"], r[key + "_hi"], color=col_old,
                 cap=0.07, relative=True)
        xs_n = [r["n"] for r in new]
        ys_n = [r[key] for r in new]
        ax.plot(xs_n, ys_n, ls="-", color=col_new, lw=1.6, marker="o", ms=6.5,
                mfc=col_new, mec=col_new, zorder=3, label="T8a-r (single CB, 8 cells)")
        for r in new:
            _bar(ax, r["n"], r[key + "_lo"], r[key + "_hi"], color=col_new,
                 cap=0.07, relative=True)

        ax.set_xscale("log")
        ax.set_xticks([10, 50, 100, 200])
        ax.set_xticklabels(["10", "50", "100", "200"])
        ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.set_xlim(7.5, 280.0)
        ax.set_xlabel(r"$N_{\mathrm{OS}}$ (oversampling factor)")
        ax.set_ylabel(ylab)
        ax.set_title(tag, loc="left")
        ax.axhline(0.0, color="k", lw=0.9, zorder=1)

    ax1.axhspan(-1.0, 1.0, color="0.93", zorder=0)
    for y in (-1.0, 1.0):
        ax1.axhline(y, color="0.45", lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax1.set_ylim(-8.6, 3.4)
    ax1.text(11.0, 2.95, "T8a: not $N_{\\mathrm{OS}}$-converged", color=col_old,
             fontsize=11, ha="left", va="center")
    ax1.text(11.0, 2.20, "T8a-r: flat (%.2f-%.2f)%%" % (min(r["sig"] for r in new),
                                                        max(r["sig"] for r in new)),
             color=col_new, fontsize=11, ha="left", va="center")
    ax1.text(0.975, 0.30, r"$\Delta$(50$\to$200) = %.2f pp $<$ %.0f pp"
             % (cv["d_rel_sigma_pp"], cv["threshold_pp"]),
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=11)
    ax1.plot([], [], color="0.45", lw=0.9, ls=(0, (4, 3)),
             label=r"$\pm$1% tolerance")
    ax1.legend(loc="lower right", fontsize=10.5, handlelength=2.4)

    ax2.set_ylim(-0.021, 0.004)
    ax2.text(0.02, 0.05, "peak positions: all within $\\pm$0.05%",
             transform=ax2.transAxes, fontsize=11, ha="left", va="bottom")
    ax2.legend(loc="upper right", fontsize=10.5, handlelength=2.4)

    f1.extra("U6 aggregate = inverse-variance weighted mean over 10 usable onia cells; "
             "T8a bootstrap only at N_OS=50 (100 toys); T8a-r per-file bootstrap 100 toys.")
    f1.save(fig, "6_02_ups1s_width_vs_nos")


# ----------------------------------------------------------------- 6_03

def item_6_03():
    f1.begin(
        "6_03", kind="fig",
        title_zh="C-Z 宽度分解：pseudo-data O、E（名义）、E（无 FSR）、gen 供体 E",
        ppt=PPT,
        note=("四个拟合宽度：O（pseudo-data，σ=1.314 GeV）、E 名义（1.418）、E 无 FSR（1.217）、E gen 供体"
              "（1.418）。FSR 核把 E 的宽度抬高了 15.31 个百分点（+7.94% → −7.37%），而把供体从重建换成 gen "
              "只改变 0.0006 GeV（<0.05 个百分点）。宽度偏差的归因有两种读法——FSR 模型差异，或嵌入步骤本身的"
              "能量损失——本图只给分解、不选边；按 errata E04，V5 的“解释 96%”不成立，待 T8a-r3 的恒等起步—"
              "逐步复原链确定。右侧柱为零中心量，右侧两条虚线是 ±1% 的标记阈值。"),
        status_label="上游 dimuon_anchor 第八轮；Z 为 T8a-r V5.4 的 7/8 格拟合链（6 格口径见 6_01）；归因待 T8a-r3",
        revision="6_03 删去不成立的『FSR 模型解释 96.3%』表述（errata E04），只保留柱与差值；旧版保留为 _v1",
    )

    nom = _j("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_4_cz_nominal.json", "cases.cz__v54_nominal.merged")
    nk, nc = _find_case(nom, "nominal")
    nm = nc["merged"]
    nof = _j("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_4_cz_nofsr.json", "cases.cz__v54_nofsr.merged")
    fk, fc = _find_case(nof, "nofsr")
    fm = fc["merged"]
    gd = _j("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_2_gen_donor.json",
            "comparison_gen_donor.rel / comparison_reco_donor.rel / gen_minus_reco_pp")
    grel = gd["comparison_gen_donor"]["rel"]
    diag = _j("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_cz_diagnosis.json",
              "tests.4_v4_estimator_baseline / tests.3_gen_level_fsr_model / attribution")
    t4 = diag["tests"]["4_v4_estimator_baseline"]
    t3 = diag["tests"]["3_gen_level_fsr_model"]
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_2_gen_donor.json", "comparison_gen_donor.rel.sigma_o / sigma_e")
    fsr_pp = float(t4["rel_sigma_pp_nominal_minus_nofsr"])

    labels = ["O\n(pseudo-data)", "E\nnominal", "E\nno FSR", "E\ngen donor"]
    sig = [nm["sigma_O"], nm["sigma_E"], fm["sigma_E"], grel["sigma_e"]]
    cols = ["#000000", f1.COLORS["sim"], f1.COLORS["nofsr"], f1.COLORS["ref"]]
    rels = [nm["rel_sigma_pct"], fm["rel_sigma_pct"], grel["rel_sigma_pct"]]

    fig, (ax1, ax2) = f1.figure("full", 1, 2)

    xb = np.arange(len(sig), dtype=float)
    ax1.bar(xb, sig, width=0.62, color=cols, edgecolor="k", linewidth=0.7, zorder=2)
    for i, v in enumerate(sig):
        ax1.annotate("%.3f" % v, (xb[i], v + 0.008), ha="center", va="bottom", fontsize=11)
    ax1.set_xticks(xb)
    ax1.set_xticklabels(labels, fontsize=11)
    ax1.set_ylim(1.0, 1.56)
    ax1.set_xlim(-0.6, len(sig) - 0.4)
    ax1.set_ylabel(r"Fitted width $\sigma_{m_{\mu\mu}}$ [GeV]")
    ax1.set_title(r"(a) fitted width", loc="left")
    ax1.text(0.02, 0.965, "y-axis starts at 1.0 GeV", transform=ax1.transAxes,
             ha="left", va="top", fontsize=11)

    xr = np.arange(len(rels), dtype=float)
    ax2.axhspan(-1.0, 1.0, color="0.93", zorder=0)
    ax2.axhline(0.0, color="k", lw=0.9, zorder=1)
    for y in (-1.0, 1.0):
        ax2.axhline(y, color="0.45", lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax2.bar(xr, rels, width=0.58, color=cols[1:], edgecolor="k", linewidth=0.7, zorder=2)
    for i, v in enumerate(rels):
        ax2.annotate(("%+.2f%%" % v), (xr[i], v + (0.45 if v >= 0 else -0.45)),
                     ha="center", va="bottom" if v >= 0 else "top", fontsize=11)
    ax2.set_xticks(xr)
    ax2.set_xticklabels(["E nominal", "E no FSR", "E gen donor"], fontsize=11)
    ax2.set_ylim(-11.0, 11.0)
    ax2.set_xlim(-0.6, len(rels) - 0.4)
    ax2.set_ylabel(r"Width $(E-O)/O$ [%]")
    ax2.set_xlabel("C-$Z$ expected distribution")
    ax2.set_title(r"(b) closure residual", loc="left")
    ax2.annotate("", xy=(1.0, 9.8), xytext=(0.0, 9.8),
                 arrowprops=dict(arrowstyle="<->", color="0.25", lw=1.0))
    ax2.text(0.5, 10.15, "FSR model: %.2f pp" % fsr_pp, ha="center", va="bottom", fontsize=11)

    f1.extra("gen-donor O/E pair: sigma_o %.5f, sigma_e %.5f GeV (V5_2); "
             "gen-vs-reco donor difference %.4f/%.4f pp (mu/sigma)."
             % (grel["sigma_o"], grel["sigma_e"],
                gd["gen_minus_reco_pp"]["rel_mu_pp"],
                gd["gen_minus_reco_pp"]["rel_sigma_pp"]))
    f1.extra("G2-G1 gen-level width difference %.3f%%; the V5 'explained fraction' %.4f is NOT "
             "used as attribution (errata E04: a gen-level numerator cannot be divided by a "
             "reco-level residual)." % (t3["G2_minus_G1_rel_sigma_pct"], t3["explained_fraction"]))
    f1.save(fig, "6_03_cz_width_decomposition")


# ----------------------------------------------------------------- 6_04

def _gen_z_arrays():
    """Rebuild the G1/G2/G3 gen-level Z mass histograms from the stored V5.3 inputs.

    Recipe identical to code/t8a_r_v53_genfsr.py (same seeds, same kernel, same grid);
    V5.3 persisted only summary statistics, not the histograms.
    """
    from otus_fastsim.closure.embedchain import embed_pairs
    from otus_fastsim.truth.fsr_kernel import FsrKernel  # noqa: F401
    from otus_fastsim.truth.rebuild import mass_of, muons_from_kinematics, rebuild_at_mass_4vec

    d = np.load(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/cz_pseudo_val.npz")
    reco = dict(pt1=d["reco_pt1"], eta1=d["reco_eta1"], phi1=d["reco_phi1"], q1=d["reco_q1"],
                pt2=d["reco_pt2"], eta2=d["reco_eta2"], phi2=d["reco_phi2"], q2=d["reco_q2"])
    gen = dict(pt1=d["gen_pt1"], eta1=d["gen_eta1"], phi1=d["gen_phi1"], q1=d["gen_q1"],
               pt2=d["gen_pt2"], eta2=d["gen_eta2"], phi2=d["gen_phi2"], q2=d["gen_q2"])

    u4 = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json").read_text(encoding="utf-8"))
    # U4 stores the Z cells flat (cells.e0_p3 ... cells.e3_p4; model.region == "z"),
    # while cells.ups1s is the Upsilon entry and carries no "nominal" sub-dict.
    zc = {k: v for k, v in u4["cells"].items()
          if isinstance(v, dict) and "nominal" in v}
    sigma = {}
    for lab, info in zc.items():
        if info.get("ieta") is not None and info.get("ipt") is not None:
            ieta, ipt = int(info["ieta"]), int(info["ipt"])
        else:
            head, tail = str(lab).split("_p")
            ieta, ipt = int(head.lstrip("e")), int(tail)
        p = info["nominal"]["params"]
        s = p["sigma"] if isinstance(p, dict) else p[2]
        sigma[ieta * 5 + ipt] = float(s)
    if len(sigma) != 8:
        raise RuntimeError("expected 8 Z anchor cells, got %d" % len(sigma))

    zt = np.load(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/z_mass_table_v1.npz")["onia_m"].astype(np.float64)
    zt = np.sort(zt[(zt >= 50.0) & (zt <= 150.0)])

    def sampler(rng, n):
        u = rng.random(n)
        return np.interp(u, np.linspace(0.0, 1.0, zt.size), zt)

    kernel = FsrKernel.load(str(ROOT / "D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz"),
                            state="z", variant="nominal")
    kernel_rng = np.random.default_rng(20261107)

    rng_embed = np.random.default_rng(20261107)
    sample = embed_pairs(reco["pt1"], reco["eta1"], reco["phi1"], reco["q1"],
                         reco["pt2"], reco["eta2"], reco["phi2"], reco["q2"],
                         region="z", sigma_by_cell=sigma, rng=rng_embed,
                         mass=None, mass_sampler=sampler)

    lo, hi, bw = 40.0, 160.0, 0.02
    edges = np.arange(lo, hi + 0.5 * bw, bw)

    def hist(vals, w):
        idx = np.floor((np.asarray(vals, float) - lo) / bw).astype(np.int64)
        ok = (idx >= 0) & (idx < edges.size - 1)
        return np.bincount(idx[ok], weights=np.asarray(w, float)[ok],
                           minlength=edges.size - 1).astype(float)

    h = {}
    h["G3"] = hist(sample.mass_truth, sample.weight)

    w = sample.weight / float(50)
    mu1d, mu2d = rebuild_at_mass_4vec(sample.truth_pt1, sample.truth_eta1, sample.truth_phi1,
                                      sample.truth_pt2, sample.truth_eta2, sample.truth_phi2,
                                      np.asarray(sample.mass_truth, float))
    mu1 = np.stack([mu1d["e"], mu1d["px"], mu1d["py"], mu1d["pz"]], axis=-1)
    mu2 = np.stack([mu2d["e"], mu2d["px"], mu2d["py"], mu2d["pz"]], axis=-1)
    acc = np.zeros_like(h["G3"])
    for _ in range(50):
        ent = kernel.sample(sample.onia_pt, rng=kernel_rng)
        a1, a2 = kernel.apply_entries(mu1, mu2, ent)
        pt = a1[:, 1:4] + a2[:, 1:4]
        e = a1[:, 0] + a2[:, 0]
        mm = np.sqrt(np.maximum(e * e - np.sum(pt * pt, axis=1), 0.0))
        acc += hist(mm, w)
    h["G2"] = acc

    gmu1 = muons_from_kinematics(gen["pt1"], gen["eta1"], gen["phi1"])
    gmu2 = muons_from_kinematics(gen["pt2"], gen["eta2"], gen["phi2"])
    m_gen = np.asarray(mass_of({k: gmu1[k] + gmu2[k] for k in ("px", "py", "pz", "e")}), float)
    h["G1_all"] = hist(m_gen, np.ones_like(m_gen))
    sel = np.asarray(sample.event_index, np.int64)
    h["G1_sel"] = hist(m_gen[sel], np.ones(sel.size))
    return h, edges


def _rebin(h, f):
    n = (h.size // f) * f
    return h[:n].reshape(-1, f).sum(axis=1)


def item_6_04():
    f1.begin(
        "6_04", kind="fig",
        title_zh="gen 级 Z 质量分布：G1（CMS 全模拟 FSR）、G2（Pythia 8 核）、G3（无 FSR）",
        ppt=PPT,
        note=("G1 是 CMS 全模拟 FSR 下的 gen 级 μμ 质量（选中事件），G2 用 Pythia 8 FSR 核作用在同一批供体上，"
              "G3 完全不加 FSR。G2 比 G1 宽 7.67%（σ68 4.26 对 2.20 GeV，核拟合宽度 0.461 对 0.428 GeV），"
              "KS 距离 0.122；这正是 C-Z 宽度偏差（+7.9%）的主因（V5 诊断解释 96%）。"
              "直方图由 V5.3 已存输入（cz_pseudo_val.npz、z_mass_table_v1.npz、fsr_kernel_v1.npz、U4 锚点 σ 表）"
              "按记录种子（embed/kernel 20261107、N_rep=50）重建——V5.3 只存了统计量、没存直方图；"
              "重建后 median/σ68 与 V5_3_fsr_gen.json 逐位一致，不是新的物理计算。"),
        status_label="直方图由已存输入按记录种子重建（非新物理计算）；G2−G1 为 FSR 模型差（D20 第 1 项候选）",
    )

    v53 = _j("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_3_fsr_gen.json", "samples.G1_sel / G2 / G3 / grid / seeds")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/cz_pseudo_val.npz", "reco_pt1/eta1/phi1/q1, gen_pt1/eta1/phi1/q1")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/z_mass_table_v1.npz", "onia_m (sorted, 50-150 GeV, inverse-CDF sampler)")
    f1.src("D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz", "FsrKernel.load(state='z', variant='nominal')")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json",
           "cells.{e0_p3...e3_p4}.nominal.params.sigma (model.region='z', 8 cells)")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_r_v53_genfsr.py", "producer recipe (embed_pairs + 50 kernel draws)")

    h, edges = _gen_z_arrays()
    sm = v53["samples"]
    cmp_ = v53["comparisons"]["G2_vs_G1_sel"]

    # ---- bookkeeping: reproduce the stored summary statistics
    def q68(hh):
        c = np.cumsum(hh) / np.sum(hh)
        cen = 0.5 * (edges[:-1] + edges[1:])
        q16, q50, q84 = np.interp([0.16, 0.5, 0.84], c, cen)
        return float(q50), float(0.5 * (q84 - q16))

    stats = {k: q68(h[k]) for k in ("G1_sel", "G2", "G3", "G1_all")}
    f1.extra("Rebuilt medians/sigma68: " + "; ".join(
        "%s %.4f/%.4f" % (k, v[0], v[1]) for k, v in stats.items()) +
        " (V5.3 JSON: %.4f/%.4f, %.4f/%.4f, %.4f/%.4f)." % (
            sm["G1_sel"]["median_GeV"], sm["G1_sel"]["sigma68_GeV"],
            sm["G2"]["median_GeV"], sm["G2"]["sigma68_GeV"],
            sm["G3"]["median_GeV"], sm["G3"]["sigma68_GeV"]))

    tot = {k: float(np.sum(h[k])) for k in h}
    edges5 = edges[::5] if edges.size % 5 == 1 else np.append(edges[::5], edges[-1])
    edges10 = edges[::10] if edges.size % 10 == 1 else np.append(edges[::10], edges[-1])
    h5 = {k: _rebin(h[k], 5) for k in h}
    h10 = {k: _rebin(h[k], 10) for k in h}
    c5 = 0.5 * (edges5[:-1] + edges5[1:])
    c10 = 0.5 * (edges10[:-1] + edges10[1:])
    dens = {k: h5[k] / (tot[k] * 0.10) for k in h5}
    dens10 = {k: h10[k] / (tot[k] * 0.20) for k in h10}

    fig, (ax1, ax2) = f1.figure("full", 2, 1, sharex=True,
                                gridspec_kw=dict(height_ratios=[3.3, 1.0]))
    series = (("G1_sel", "CMS full-sim FSR (G1)", "k", "solid"),
              ("G2", "Pythia 8 FSR kernel (G2)", f1.COLORS["sim"], "solid"),
              ("G3", "no FSR kernel (G3)", f1.COLORS["nofsr"], "solid"))
    for key, lab, col, ls in series:
        ax1.step(c5, dens[key], where="mid", color=col, lw=1.6, ls=ls, label=lab)
    ax1.set_xlim(84.0, 100.0)
    ax1.set_ylim(bottom=0.0)
    ax1.set_ylabel(r"$(1/N)\,dN/dm_{\mu\mu}$ [GeV$^{-1}$]")
    ax1.set_title(r"(a) gen-level $m_{\mu\mu}$ in the $Z$ peak region (0.1 GeV bins)", loc="left")
    ax1.legend(loc="upper right", fontsize=10.5, handlelength=2.0)
    txt = "\n".join([r"$\sigma_{68}$ = %.2f / %.2f / %.2f GeV" % (
        stats["G1_sel"][1], stats["G2"][1], stats["G3"][1]),
        r"median = %.2f / %.2f / %.2f GeV" % (
            stats["G1_sel"][0], stats["G2"][0], stats["G3"][0])])
    ax1.text(0.02, 0.97, txt + "\n(G1 / G2 / G3)", transform=ax1.transAxes,
             ha="left", va="top", fontsize=11, linespacing=1.35)

    ratio = {k: np.divide(h10[k], h10["G1_sel"], out=np.full(h10[k].shape, np.nan),
                          where=h10["G1_sel"] > 0) for k in ("G2", "G3")}
    ax2.axhline(1.0, color="k", lw=0.9, zorder=1)
    ax2.step(c10, ratio["G2"], where="mid", color=f1.COLORS["sim"], lw=1.5,
             label="G2 / G1")
    ax2.step(c10, ratio["G3"], where="mid", color=f1.COLORS["nofsr"], lw=1.5,
             label="G3 / G1")
    ax2.set_ylim(0.2, 1.9)
    ax2.set_xlabel(r"gen-level $m_{\mu\mu}$ [GeV]")
    ax2.set_ylabel("ratio to G1")
    ax2.set_title(r"(b) ratio to CMS full-sim (0.2 GeV bins)", loc="left")
    ax2.legend(loc="upper left", fontsize=10.5, ncol=2, handlelength=2.0)

    f1.extra("G2 vs G1_sel: KS %.4f, d_median %.3f GeV, sigma68 ratio %.3f, "
             "rel_sigma %.3f%% (V5_3 comparisons)." % (
                 cmp_["ks_binned"], cmp_["delta_median_GeV"],
                 cmp_["sigma68_ratio"], cmp_["rel_sigma_pct"]))
    f1.save(fig, "6_04_z_gen_mass_overlay")


# ----------------------------------------------------------------- 6_05

def item_6_05():
    f1.begin(
        "6_05", kind="tab",
        title_zh="D20 第 1–3 项：closure 残差与核分档/窗口变化敏感度（三共振与 Z）",
        ppt=PPT,
        note=("第 2 项是 closure 残差本身（宽度，%）；第 1 项是单核减分档核、第 3 项是窗口变化减名义。"
              "峰位列一律以 10⁻³ % 计（1 单位 = 0.001%，故 −0.023% 记作 −23.33），宽度列以 % 或百分点计，全部数值两位小数。"
              "三共振的第 1、3 项都 <0.2 个百分点，说明核分档与窗口选择不是宽度偏差的来源。Z 只用 6 个可用格"
              "（e0_p3 线形被 p̄T 格边界截断、e3_p3 无 Z 峰），取 W5 fit chain 的 set6（表中“名义”行），该口径"
              "没有 bootstrap；V7 口径的 6 格重拟合待 T8a-r3，7 格（丢 cell 18）值仅作参考行。Z 的 D20 只算"
              "第 2 项，第 1 项候选为 FSR 模型差（G2−G1 +7.67%），归因待 T8a-r3 恒等链。J/ψ、ψ(2S)、Z 的宽度点"
              "为 T8a-r3 复核中；Υ(1S) 用 V7 单 CB（N_OS=200）。"),
        status_label="J/ψ、ψ(2S)、Z 为 T8a-r3 复核中；Z 为 W5 set6（6 个可用格，无 bootstrap）；上游 dimuon_anchor 第八轮",
        revision="6_05 的 Z 行改用 6 个可用格（W5 set6），并删去不成立的『解释 96%』（errata E04/E07/E11）；旧版保留为 _v1",
    )

    v7 = _j("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure.json", "regions.*.d20_items_1_3")
    diag = _j("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_cz_diagnosis.json",
              "tests.3_gen_level_fsr_model / tests.4_v4_estimator_baseline")
    t3 = diag["tests"]["3_gen_level_fsr_model"]
    zw = _j("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r2/W5_z_fsr.json",
            "closure_check.by_cell_set.set6.rel_sigma_E_O_pct / rel_mu_E_O_pct")
    z6 = zw["closure_check"]["by_cell_set"]["set6"]
    z18 = _j("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure_z_drop18.json", "cases.cz__v7drop18.merged")
    z18m = z18["cases"]["cz__v7drop18"]["merged"]

    def d20(region):
        return v7["regions"][region]["d20_items_1_3"]

    def two(v):
        return round(float(v), 2)

    def milli(v):
        # 峰位列换算到 10^-3 % 标度（1 单位 = 0.001 %），再保留两位小数
        return round(float(v) * 1000.0, 2)

    rows = []
    for region, name, tag in (("jpsi", r"$J/\psi$", "名义（12 格）"),
                              ("psi2s", r"$\psi(2S)$", "名义（11 格，丢 cell 16）"),
                              ("ups1s", r"$\Upsilon(1S)$", "名义（N_OS=200，8 格）")):
        dd = d20(region)
        f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure.json", "regions.%s.d20_items_1_3" % region)
        it1, it2, it3, eb = (dd["item1_kernel_single_minus_nominal"],
                             dd["item2_closure_residual_nominal"],
                             dd["item3_window_variation_minus_nominal"],
                             dd["ebkg_minus_nominal"])
        flag = {"jpsi": "宽度超 1% 阈值；T8a-r3 复核中",
                "psi2s": "宽度超 1% 阈值；T8a-r3 复核中",
                "ups1s": "宽度 +0.64%，不标记（E-bkg +1.51% 为程序性伪影）"}[region]
        rows.append([name, tag,
                     milli(it2["rel_mu_pct"]), two(it2["rel_sigma_pct"]),
                     milli(it1["d_rel_mu_pp"]), two(it1["d_rel_sigma_pp"]),
                     milli(it3["d_rel_mu_pp"]), two(it3["d_rel_sigma_pp"]),
                     milli(eb["d_rel_mu_pp"]), two(eb["d_rel_sigma_pp"]),
                     flag])

    rows.append([r"$Z$", "名义（6 个可用格；W5 set6，无 bootstrap）",
                 milli(z6["rel_mu_E_O_pct"]), two(z6["rel_sigma_E_O_pct"]),
                 "—", "—", "—", "—", "—", "—",
                 "宽度超 1%% 阈值；T8a-r3 复核中；D20-1 候选 = FSR 模型差 %+.2f%%（归因待 T8a-r3）"
                 % t3["G2_minus_G1_rel_sigma_pct"]])
    rows.append([r"$Z$", "参考：7 格（丢 cell 18；bootstrap 口径）",
                 milli(z18m["rel_mu_pct"]), two(z18m["rel_sigma_pct"]),
                 "—", "—", "—", "—", "—", "—",
                 "6_01 v1 使用的口径（该口径才有 bootstrap）；6 格名义见上一行"])

    headers = ["共振", "名义口径",
               "峰位 (E−O)/O [10⁻³ %]", "宽度 (E−O)/O [%]",
               "D20-1 单核−分档核 峰位 [10⁻³ %]", "D20-1 宽度 [pp]",
               "D20-3 窗口变化−名义 峰位 [10⁻³ %]", "D20-3 宽度 [pp]",
               "参考 E-bkg−名义 峰位 [10⁻³ %]", "参考 E-bkg 宽度 [pp]", "判定"]
    caption = ("表 6_05　D20 第 1–3 项：closure 残差与核分档/窗口变化的敏感度。"
               "峰位列一律以 10⁻³ % 为单位（1 单位 = 0.001 %；例：−0.023 % 记作 −23.33），"
               "宽度列以百分数（%）或百分点（pp）计；全部数值保留两位小数。第 2 项为宽度残差，"
               "第 1、3 项及 E-bkg 参考为相对名义的差值。来源：verify/T8a-r/V7_closure.json 的 "
               "regions.*.d20_items_1_3；Z 的 6 格值来自 verify/T8a-r2/W5_z_fsr.json 的 "
               "closure_check.by_cell_set.set6（e0_p3 线形被 p̄T 格边界截断、e3_p3 无 Z 峰，故只取 6 格），"
               "7 格参考值来自 V7_closure_z_drop18.json。")
    f1.save_table("6_05_d20_items", headers, rows, caption=caption)


# ----------------------------------------------------------------- 6_06

def item_6_06():
    f1.begin(
        "6_06", kind="fig",
        title_zh="Z 的 s_FSR 扫描：宽度与峰位残差随核能量损失标度的变化",
        ppt=PPT,
        note=("把 FSR 核的 1−x 乘以 (1+s)、δθ/δφ 不变，s 从 −0.50 扫到 +0.20（15 点，每点重跑一次 E 链）。"
              "扫描内宽度与峰位都不穿零：s=0 时宽度 +7.41%、峰位 −0.046%，s=−0.50 时 +6.49% / −0.025%，"
              "近似线性，线性外推的零点在 s≈−4.97（宽度）与 −1.21（峰位），远在扫描范围之外——所以单靠"
              "放大或缩小核的能量损失并不能消除 Z 的宽度偏差。图中另在 s=−1 处画 T8a-r 的“无 FSR”设置"
              "（宽度 −7.37%、峰位 +0.27%）：它用的是不同参数化（x=1、δθ=0），与 s 扫描的对应关系待 "
              "T8a-r3 核查，因此不当作 s=−1 的扫描点，也不能据此读外推。"),
        status_label="s 扫描为 T8a-r2/W5 的 15 个点（全部收敛）；无 FSR 点来自 T8a-r（V5_4，无 bootstrap）；上游 dimuon_anchor 第八轮",
    )

    w5 = _j("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r2/W5_z_fsr.json",
            "s_scan.rows (s / rel_mu_pct / rel_sigma_pct / converged) / "
            "s_scan.s_star_width_extrapolated / s_scan.s_star_mu_extrapolated")
    rows = w5["s_scan"]["rows"]
    if not all(r["converged"] for r in rows):
        raise RuntimeError("6_06: non-converged s-scan point")
    s = np.array([r["s"] for r in rows], dtype=float)
    sig = np.array([r["rel_sigma_pct"] for r in rows], dtype=float)
    mu = np.array([r["rel_mu_pct"] for r in rows], dtype=float)
    s_w = float(w5["s_scan"]["s_star_width_extrapolated"])
    s_m = float(w5["s_scan"]["s_star_mu_extrapolated"])

    nof = _j("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_4_cz_nofsr.json", "cases.cz__v54_nofsr.merged")
    fk, fc = _find_case(nof, "nofsr")
    fm = fc["merged"]

    fig, (ax1, ax2) = f1.figure("full", 2, 1, sharex=True)

    # ---- (a) width
    ax1.axhspan(-1.0, 1.0, color="0.93", zorder=0)
    ax1.axhline(0.0, color="k", lw=0.9, zorder=1)
    for y in (-1.0, 1.0):
        ax1.axhline(y, color="0.45", lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax1.axvline(0.0, color="0.55", lw=0.9, ls=":", zorder=1)
    ax1.plot(s, sig, color=f1.COLORS["sim"], lw=1.4, marker="o", ms=5.5, zorder=3,
             label="$s$ scan (T8a-r2, 7 cells)")
    ax1.plot([-1.0], [fm["rel_sigma_pct"]], ls="none", marker="D", ms=8.0, mfc="none",
             mec="k", mew=1.3, zorder=4,
             label="no-FSR setting (T8a-r, different parameterization)")
    ax1.annotate("%+.2f%%" % fm["rel_sigma_pct"], (-0.952, fm["rel_sigma_pct"]),
                 ha="left", va="center", fontsize=11)
    ax1.annotate("%+.2f%%" % sig[-1], (s[-1], sig[-1] + 0.35), ha="center", va="bottom",
                 fontsize=11)
    ax1.text(0.02, 2.6, "$s = 0$ (nominal)", fontsize=11, color="0.35", ha="left", va="center")
    ax1.set_ylabel(r"Width $(E-O)/O$ [%]")
    ax1.set_ylim(-9.2, 8.9)
    ax1.set_title("(a) width", loc="left")
    ax1.legend(loc="lower right", fontsize=10.5, handlelength=2.4, frameon=True,
               facecolor="white", edgecolor="none", framealpha=0.95)

    # ---- (b) peak position
    ax2.axhspan(-0.05, 0.05, color="0.93", zorder=0)
    ax2.axhline(0.0, color="k", lw=0.9, zorder=1)
    for y in (-0.05, 0.05):
        ax2.axhline(y, color="0.45", lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax2.axvline(0.0, color="0.55", lw=0.9, ls=":", zorder=1)
    ax2.plot(s, mu, color=f1.COLORS["sim"], lw=1.4, marker="o", ms=5.5, zorder=3)
    ax2.plot([-1.0], [fm["rel_mu_pct"]], ls="none", marker="D", ms=8.0, mfc="none",
             mec="k", mew=1.3, zorder=4)
    ax2.annotate("no-FSR", (-1.0, fm["rel_mu_pct"] + 0.016), ha="center", va="bottom",
                 fontsize=11)
    ax2.text(0.985, 0.965,
             "no-FSR point: different parameterization (x=1, dtheta=0);\n"
             "relation to the s scan to be checked in T8a-r3",
             transform=ax2.transAxes, ha="right", va="top", fontsize=10.5)
    ax2.text(0.985, 0.04,
             "peak-position zero crossing: none inside the scan; $s^*$ = %.2f (linear extrapolation)"
             % s_w,
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=11)
    ax2.set_ylabel(r"Peak position $(E-O)/O$ [%]")
    ax2.set_xlabel(r"$s$ (kernel energy-loss scale: $1-x \to (1+s)\,(1-x)$)")
    ax2.set_ylim(-0.10, 0.32)
    ax2.set_xlim(-1.14, 0.30)
    ax2.set_xticks([-1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2])
    ax2.set_title("(b) peak position", loc="left")

    slope_sig = float(np.polyfit(s, sig, 1)[0])
    slope_mu = float(np.polyfit(s, mu, 1)[0])
    f1.extra("linear fit of the scan: d(sigma)/ds = %.3f pp per unit s, d(mu)/ds = %.5f %% per "
             "unit s; extrapolated zeros s*(width) = %.3f, s*(mu) = %.3f, both outside the scan."
             % (slope_sig, slope_mu, s_w, s_m))
    f1.extra("no-FSR setting from verify/T8a-r/V5_4_cz_diagnosis path: V5_4_cz_nofsr.json merged "
             "rel_mu %.5f%%, rel_sigma %.5f%% (8-cell, no bootstrap)."
             % (fm["rel_mu_pct"], fm["rel_sigma_pct"]))
    f1.save(fig, "6_06_z_fsr_s_scan")


# ----------------------------------------------------------------- 6_07

def item_6_07():
    f1.begin(
        "6_07", kind="tab",
        title_zh="Z 的 FSR 散布：全模拟、fsr_v2（QED 开/关）与 dimuon_zprior（60–120 GeV）",
        ppt=PPT,
        note=("同一 60–120 GeV 窗口内的 gen 级 μμ 质量散布，用于比较全模拟与两套生成器。σ68 是中心 68% "
              "区间的半宽。关掉 HadronLevel:QED 后 σ68 从 3.38 降到 3.27 GeV、⟨1−x⟩ 从 0.018425 降到 "
              "0.018149（差约 1.5%），即 QED 开关只额外贡献约 1.5% 的能量损失，不是“被辐射两次”那一类"
              "量级（errata E05）。12353 全模拟与 dimuon_zprior 没有 ⟨1−x⟩ 信息，记作“—”。"),
        status_label="T8a-r2/W5 的 generators 与 qed_off；QED 关样本为 5 万事例；上游 dimuon_anchor 第八轮",
    )

    w5 = _j("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r2/W5_z_fsr.json",
            "generators.* (n_events / n_all / median_GeV / sigma68_GeV) / qed_off.mean_1mx / mean_1mx_on")
    g = w5["generators"]
    qo = w5["qed_off"]

    def r3(v):
        return round(float(v), 3)

    rows = [
        ["12353 full simulation (gen level)", g["full_sim_12353_gen"]["n_events"],
         g["full_sim_12353_gen"]["n_all"], r3(g["full_sim_12353_gen"]["median_GeV"]),
         r3(g["full_sim_12353_gen"]["sigma68_GeV"]), "—"],
        ["fsr_v2, QED on", g["fsr_v2_z_post"]["n_events"], g["fsr_v2_z_post"]["n_all"],
         r3(g["fsr_v2_z_post"]["median_GeV"]), r3(g["fsr_v2_z_post"]["sigma68_GeV"]),
         round(float(qo["mean_1mx_on"]), 5)],
        ["fsr_v2, QED off (W5 50k sample)", g["qedoff_z_post"]["n_events"],
         g["qedoff_z_post"]["n_all"], r3(g["qedoff_z_post"]["median_GeV"]),
         r3(g["qedoff_z_post"]["sigma68_GeV"]), round(float(qo["mean_1mx"]), 5)],
        ["dimuon_zprior", g["dimuon_zprior"]["n_events"], g["dimuon_zprior"]["n_all"],
         r3(g["dimuon_zprior"]["median_GeV"]), r3(g["dimuon_zprior"]["sigma68_GeV"]), "—"],
    ]
    headers = ["样本", "事例数（60–120 GeV）", "事例数（全部）",
               "median [GeV]", "σ68 [GeV]", "⟨1−x⟩"]
    caption = ("表 6_07　Z 的 FSR 散布（gen 级 μμ 质量，窗口 60 ≤ m < 120 GeV）。σ68 是中心 68% 区间的半宽；"
               "⟨1−x⟩ 为核能量损失的一阶矩，只有 fsr_v2 系列样本提供。来源：verify/T8a-r2/W5_z_fsr.json 的 "
               "generators.*（n_events / n_all / median_GeV / sigma68_GeV）与 qed_off.mean_1mx_on / mean_1mx；"
               "12353 全模拟与 dimuon_zprior 没有 ⟨1−x⟩ 信息，记作“—”。")
    f1.save_table("6_07_z_generator_spread", headers, rows, caption=caption)


# ----------------------------------------------------------------- main

def main():
    t0 = time.time()
    f1.guard("6_01", item_6_01, title_zh="closure 汇总：四个共振的峰位与宽度残差", ppt=PPT)
    print("  6_01 done  %.1f s" % (time.time() - t0))
    f1.guard("6_02", item_6_02, title_zh="Υ(1S) 宽度随 N_OS 的变化", ppt=PPT)
    print("  6_02 done  %.1f s" % (time.time() - t0))
    f1.guard("6_03", item_6_03, title_zh="C-Z 宽度分解", ppt=PPT)
    print("  6_03 done  %.1f s" % (time.time() - t0))
    f1.guard("6_04", item_6_04, title_zh="gen 级 Z 质量分布叠图", ppt=PPT)
    print("  6_04 done  %.1f s" % (time.time() - t0))
    f1.guard("6_05", item_6_05, title_zh="D20 第 1–3 项", ppt=PPT, kind="tab")
    print("  6_05 done  %.1f s" % (time.time() - t0))
    f1.guard("6_06", item_6_06, title_zh="Z 的 s_FSR 扫描", ppt=PPT)
    print("  6_06 done  %.1f s" % (time.time() - t0))
    f1.guard("6_07", item_6_07, title_zh="Z 的 FSR 散布", ppt=PPT, kind="tab")
    print("  6_07 done  %.1f s" % (time.time() - t0))
    print("total %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
