#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""fig1_ch3.py -- Chapter 3 (K_sim 与基线, P2) figures and tables for FIG1.

Reads only existing JSON / npz produced by T6 and T7b.  No model is executed,
no event is generated and no GPU is touched (task book R1/R3).  Run from the
workspace root:

    $env:PYTHONIOENCODING="utf-8"; $env:MPLBACKEND="Agg"
    & repo\.venv\Scripts\python.exe code\fig1_ch3.py
"""

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import json
import sys
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

import fig1_common as f1

f1.limit_threads(2)

PPT = "第3章 K_sim 与基线（P2）"
MODELS = ["B0", "B0phi", "B0e", "B5"]
LBL = f1.BASELINE_LABELS
COL = f1.COLORS
ROOT = f1.ROOT

VAL = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_baselines_val.json"
CROSS = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_baselines_crossprocess.json"
SPEED = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_baselines_speed.json"
EVAL = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_eval/%s__%s.json"
T6 = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/cache_h4/sample_b0_val.npz"
T6META = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/cache_h4/sample_b0_val_meta.json"
PREREG = "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PREREG_G2.md"
S9 = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S9_training.json"


def jload(rel):
    with open(ROOT / rel, "r", encoding="utf-8") as fh:
        return json.load(fh)


_EVAL = {}


def s6(model, dataset="val"):
    """Evaluations block of one S6 per-dataset file (Bprime caliber)."""
    key = (model, dataset)
    if key not in _EVAL:
        d = jload(EVAL % (model, dataset))
        _EVAL[key] = d["evaluations"]["Bprime"]["evaluation"]
    return _EVAL[key]


def _short_cell(key):
    # "eta0_pt1_qp" -> "e0p1+"
    return "e%sp%s%s" % (key[3], key[8], "+" if key.endswith("qp") else "\u2212")


# ====================================================================== 3_01
V2 = "D:/otus_program_data/otus_fastsim/artifacts/b0_gauss_params_v2.json"
CELLS = [
    (0, 1, +1, r"$0.0 \leq |\eta| < 0.6$", r"$5 \leq p_T < 8$ GeV"),
    (2, 2, -1, r"$1.2 \leq |\eta| < 1.8$", r"$8 \leq p_T < 15$ GeV"),
    (3, 1, +1, r"$1.8 \leq |\eta| < 2.4$", r"$5 \leq p_T < 8$ GeV"),
]
COMPONENTS = [
    ("truth_r_k", "model_r_k", r"$r_k$ (ratio)", 0.08, 1.0),
    ("truth_d_eta", "model_d_eta", r"$\Delta\eta$ [$10^{-3}$]", 0.006, 1e3),
    ("truth_d_phi", "model_d_phi", r"$\Delta\phi$ [$10^{-3}$]", 0.005, 1e3),
]


def _b0_v2_tables():
    """Per-fine-cell Gaussian parameters of the B0 v2 table (caliber B')."""
    d = jload(V2)
    n_cells = len(d["cells"])
    med = {c: np.full(n_cells + 2, np.nan) for c in ("r_k", "d_eta", "d_phi")}
    sig = {c: np.full(n_cells + 2, np.nan) for c in ("r_k", "d_eta", "d_phi")}
    for rec in d["cells"]:
        i = int(rec["cell"])
        for c in med:
            med[c][i] = rec["params"][c]["med"]
            sig[c][i] = rec["params"][c]["sigma68"]
    for rec in d["outside"]:
        i = n_cells + (0 if int(rec["q"]) > 0 else 1)
        for c in med:
            med[c][i] = rec["params"][c]["med"]
            sig[c][i] = rec["params"][c]["sigma68"]
    eta_e = np.asarray(d["grid"]["eta_edges"], dtype=np.float64)
    pt_e = np.asarray(d["grid"]["pt_edges"], dtype=np.float64)
    return d, eta_e, pt_e, med, sig


def _gauss_mixture(x, med, sig, w):
    """PDF of sum_i w_i Normal(x; med_i, sig_i) at the points x (analytic, no sampling)."""
    z = (np.asarray(x)[None, :] - med[:, None]) / sig[:, None]
    pdf = np.exp(-0.5 * z * z) / (np.sqrt(2.0 * np.pi) * sig[:, None])
    return (w[:, None] * pdf).sum(axis=0)


def fig_301():
    f1.begin(
        "3_01", kind="fig",
        title_zh="truth 残差分布示例：3 个代表性 D4 格（叠加 B0 v2）",
        ppt=PPT,
        note=("3 个代表性 D4 格中 truth（12353 val，口径 B′、B 半）与 B0 v2 的 r_k、Δη、Δφ 分布"
              "（对数 y）。B0 曲线为按行所属 fine cell 加权的解析高斯混合，无抽样；B0 中心宽度"
              "与 truth 接近，但 r_k 的尾部明显偏薄——这是 C1 尾部判据大面积超格的主因。B0e 的"
              "逐行预测未存档，格内 f3 以 S6 B′ 数值标注（S6 与 B0 同用 v2 参数）。"),
        status_label="B0 v2（口径 B′），解析混合、无抽样；B0e 仅给出 S6 B′ f3 数值",
        revision="3_01 改用 B0 v2（口径 B'）参数；旧版用 v1（T6 缓存）",
    )
    f1.src(T6, "truth_r_k, truth_d_eta, truth_d_phi, gen_eta, gen_pt, gen_q, "
               "event_key, val_event, val_pass_dxy",
           "T6 缓存；再要求 pass_dxy 并限定 val B 半（event%20==11）")
    f1.src(T6META, "dataset", "缓存的数据集（sim12353_muons_v1，val 子样本）")
    f1.src(V2, "params_version, caliber.id, git_commit, grid.eta_edges, grid.pt_edges, "
               "cells[*].params.{r_k,d_eta,d_phi}.{med,sigma68}",
           "B0 v2 参数（口径 B′，fine 12×12×2 网格）")
    for _m in ("B0", "B0e"):
        f1.src(EVAL % (_m, "val"),
               "evaluations.Bprime.evaluation.C1.cells[*].f3.{truth,model}",
               "S6 B′ 的格内 f3（B 半 truth）")
    f1.extra("truth 直方图：T6 缓存的 A′ 行（ΔR<0.01）再要求 pass_dxy，并限定 val B 半；"
             "B0 曲线：b0_gauss_params_v2.json 的逐 fine-cell 高斯按该格行组成加权（解析，无抽样）；"
             "格内 f3 数值来自 S6 B′（A 半模型 vs B 半 truth，S6 同用 v2 参数）")

    z = np.load(ROOT / T6, allow_pickle=True)
    ev = np.asarray(z["val_event"])[np.asarray(z["event_key"])]
    dxy = np.asarray(z["val_pass_dxy"])[np.asarray(z["event_key"])] == 1
    keep = dxy & (ev % 20 == 11)
    ab = np.abs(np.asarray(z["gen_eta"]))
    gp = np.asarray(z["gen_pt"])
    gq = np.asarray(z["gen_q"])
    eb = np.digitize(ab, [0.6, 1.2, 1.8, 2.4])
    pb = np.digitize(gp, [5.0, 8.0, 15.0, 40.0, 200.0])
    qb = (gq < 0).astype(np.int64)  # int64: fcell uses 288+q as the outside index
    arr = {}
    for _tk, _mk, _lab, _lim, _scale in COMPONENTS:
        arr[_tk] = np.asarray(z[_tk])
        arr[_mk] = np.asarray(z[_mk])

    v2, eta_e, pt_e, med_tab, sig_tab = _b0_v2_tables()
    n_fine = len(v2["cells"])
    f_eta = np.digitize(ab, eta_e[1:-1])
    f_pt = np.digitize(gp, pt_e[1:-1])
    fcell = (f_eta * 12 + f_pt) * 2 + qb
    outside = (ab >= eta_e[-1]) | (gp < pt_e[0]) | (gp >= pt_e[-1])
    fcell[outside] = n_fine + qb[outside]
    c1b0 = {c["cell_key"]: c for c in s6("B0")["C1"]["cells"]}
    c1be = {c["cell_key"]: c for c in s6("B0e")["C1"]["cells"]}

    keys = []
    fig, axes = f1.figure("full", 3, 3)
    for i, (e, p, q, eta_lab, pt_lab) in enumerate(CELLS):
        m = keep & (eb == e) & (pb == p) & (qb == (1 if q < 0 else 0))
        key = "eta%d_pt%d_q%s" % (e, p, "p" if q > 0 else "m")
        keys.append(key)
        cells_in, counts = np.unique(fcell[m], return_counts=True)
        weights = counts.astype(np.float64) / counts.sum()
        for j, (tk, mk, xlab, lim, scale) in enumerate(COMPONENTS):
            ax = axes[i, j]
            edges = np.linspace(-lim, lim, 81) * scale
            h, _ = np.histogram(arr[tk][m] * scale, bins=edges)
            ax.stairs(np.where(h > 0, h, np.nan), edges, color="k", lw=1.5,
                      label="truth")
            comp = mk.replace("model_", "")
            x = np.linspace(-lim, lim, 1201) * scale
            pdf = _gauss_mixture(x / scale, med_tab[comp][cells_in],
                                 sig_tab[comp][cells_in], weights)
            y_curve = pdf * counts.sum() * (2.0 * lim / 80.0)
            ax.plot(x, y_curve, color=COL["B0"], lw=1.7,
                    label="B0 v2")
            if i == 0 and j == 0:
                h00, e00, x00, y00 = h, edges, x, y_curve
            ax.set_yscale("log")
            ax.set_ylim(bottom=0.7)
            ax.set_xlim(-lim * scale, lim * scale)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            if scale != 1.0:
                ax.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))
            if i == 2:
                ax.set_xlabel(xlab, fontsize=11.5)
            if j == 0:
                ax.set_ylabel("pairs / bin")
            title = ([xlab] if i == 0 else []) + [eta_lab, pt_lab + r", $q=%+d$" % q]
            ax.set_title("\n".join(title), fontsize=11)
    f3line = "; ".join(
        "%.2f / %.2f / %.2f" % (100.0 * c1b0[k]["f3"]["truth"],
                                100.0 * c1b0[k]["f3"]["model"],
                                100.0 * c1be[k]["f3"]["model"])
        for k in keys)
    fig.supxlabel(
        "truth: T6 cache, caliber B′ (dR<0.01 & pass_dxy), 12353 val B half; B0: analytic Gaussian mixture from\n"
        "D:/otus_program_data/otus_fastsim/artifacts/b0_gauss_params_v2.json (params_version v2, caliber B′); weights = fine-cell composition\n"
        "of these rows, no sampling; S6 uses the same v2 parameters. $f_3$ [%] (truth / B0 / B0e), rows top \u2192 bottom:\n"
        + f3line,
        x=0.012, ha="left", va="bottom", fontsize=11, color="0.35")
    # compact framed legend in the upper-right corner of panel [0,0]: the peak
    # stays near x = 0 and the frame only covers the sparse tail (x > ~0.04,
    # 1-5 counts), so the panel keeps the same y scale as its siblings
    leg = axes[0, 0].legend(loc="upper right", fontsize=11, frameon=True,
                            framealpha=1.0, facecolor="white",
                            edgecolor="0.75", borderpad=0.25,
                            handlelength=1.0, handletextpad=0.4,
                            labelspacing=0.25, borderaxespad=0.35)
    # check where the frame landed and confirm it is clear of the data
    fig.canvas.draw()
    _rend = fig.canvas.get_renderer()
    _lbb = leg.get_window_extent(_rend)
    _abb = axes[0, 0].get_window_extent(_rend)
    _inv = axes[0, 0].transData.inverted()
    (_x0, _), (_x1, __) = _inv.transform(
        [(_lbb.x0, _lbb.y0), (_lbb.x1, _lbb.y1)])
    _ctr = 0.5 * (e00[1:] + e00[:-1])
    _inb = (_ctr >= _x0) & (_ctr <= _x1)
    _hmax = float(h00[_inb].max()) if _inb.any() else 0.0
    _cmask = (x00 >= _x0) & (x00 <= _x1)
    _data_max = max(_hmax, float(np.nanmax(y00[_cmask])))
    _frac = (_lbb.y0 - _abb.y0) / _abb.height
    _bot, _top = axes[0, 0].get_ylim()
    _leg_bot = 10.0 ** (np.log10(_bot) + _frac * (np.log10(_top) - np.log10(_bot)))
    print("     3_01 legend: x span [%.3f, %.3f], bottom %.1f, max data under it %.1f"
          % (_x0, _x1, _leg_bot, _data_max))
    if _leg_bot < 1.5 * _data_max:  # spare headroom, capped to keep the scale comparable
        _new_top = 10.0 ** (np.log10(_bot) + (np.log10(1.5 * _data_max) - np.log10(_bot))
                            / max(_frac, 0.05))
        axes[0, 0].set_ylim(bottom=_bot, top=min(_new_top, 2.0e3))
    f1.save(fig, "3_01_truth_residual_examples")


# ====================================================================== 3_02
def fig_302():
    f1.begin(
        "3_02", kind="fig",
        title_zh="φ 结构对比：8 组（|η| × 电荷）× 12 φ bin 的 r_k 中位数",
        ppt=PPT,
        note=("8 组 × 12 φ bin 的 r_k 中位数：truth 的 φ 调制幅度从中心区约 2×10⁻³ 增至前向"
              "约 1×10⁻²。B0/B0e 几乎没有 φ 结构（χ²/ndf 全不通过），B0φ 复现了大部分组，"
              "但在 |η|>1.8 的前向组仍失败。"),
        status_label="T7b S6 v1.2，val（模型 A 半 vs truth B 半）；B0 占位，非最终",
    )
    field = ("evaluations.Bprime.evaluation.C2.groups[0..7].bins[0..11]."
             "{med_truth, med_model, s0, delta, chi2_per_ndf}")
    for _m in ("B0", "B0phi", "B0e"):
        f1.src(EVAL % (_m, "val"), field, "S6 C2 中间结果")

    c2 = {m: s6(m)["C2"] for m in ("B0", "B0phi", "B0e")}
    groups = c2["B0"]["groups"]
    fig, axes = f1.figure("full", 2, 4, sharex="col", sharey="col")

    # per-column y limits (charge +1 and -1 share the scale)
    for j in range(4):
        lo, hi = np.inf, -np.inf
        for r in range(2):
            gi = 2 * j + r
            for mm in ("B0", "B0phi", "B0e"):
                g = c2[mm]["groups"][gi]
                y = np.array([b["med_model"] for b in g["bins"]])
                lo, hi = min(lo, y.min()), max(hi, y.max())
            g = groups[gi]
            mt = np.array([b["med_truth"] for b in g["bins"]])
            s0 = np.array([b["s0"] for b in g["bins"]])
            lo = min(lo, float((mt - s0).min()))
            hi = max(hi, float((mt + s0).max()))
        span = hi - lo
        axes[0, j].set_ylim(lo - 0.10 * span, hi + 0.26 * span)

    for j in range(4):
        for r in range(2):
            gi = 2 * j + r
            g = groups[gi]
            ax = axes[r, j]
            phi = np.array([0.5 * (b["phi_range"][0] + b["phi_range"][1]) for b in g["bins"]])
            mt = np.array([b["med_truth"] for b in g["bins"]])
            s0 = np.array([b["s0"] for b in g["bins"]])
            ax.axhline(0.0, color="0.65", lw=0.8, zorder=0)
            for mm, ls, lw, zo in (("B0", "-", 1.6, 3), ("B0e", (0, (4, 2)), 1.8, 4),
                                   ("B0phi", "-", 1.9, 5)):
                gm = c2[mm]["groups"][gi]
                y = np.array([b["med_model"] for b in gm["bins"]])
                ax.plot(phi, y, ls=ls, color=COL[mm], lw=lw, zorder=zo)
            ax.errorbar(phi, mt, yerr=s0, fmt="o", ms=4.5, color="k", lw=1.0,
                        capsize=2, zorder=6)
            chi = g["chi2_per_ndf"]
            clab = r"$\chi^2$/ndf %.1f (%s)" % (chi, "pass" if chi <= 2 else "fail")
            if r == 0:
                ax.set_title(r"$%.1f \leq |\eta| < %.1f$" % tuple(g["eta_range"])
                             + "\n" + clab, fontsize=11.5)
            else:
                ax.set_title(clab, fontsize=11.5)
                ax.set_xlabel(r"$\phi$ [rad]")
            if j == 0:
                ax.set_ylabel(("$q=%+d$\nmedian $r_k$" % g["charge"]), fontsize=11.5)

    for ax in axes[1, :]:
        ax.set_xticks([-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi])
        ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
        ax.set_xlim(-np.pi, np.pi)

    handles = [
        Line2D([], [], color="k", marker="o", ls="-", lw=1.0, ms=4.5,
               label="truth (val B half; bars $s_0$)"),
        Line2D([], [], color=COL["B0"], ls="-", lw=1.6, label=LBL["B0"]),
        Line2D([], [], color=COL["B0phi"], ls="-", lw=1.9, label=LBL["B0phi"]),
        Line2D([], [], color=COL["B0e"], ls=(0, (4, 2)), lw=1.8, label=LBL["B0e"]),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=4, fontsize=11,
               frameon=False, title="per-column $y$ scale; B0e coincides with B0 (same medians), drawn dashed",
               title_fontsize=11)
    f1.save(fig, "3_02_phi_structure_by_baseline")


# ====================================================================== 3_03
def fig_303():
    f1.begin(
        "3_03", kind="fig",
        title_zh="尾部比例：40 个 D4 格中 f3、f5 的模型 / truth",
        ppt=PPT,
        note=("40 个 D4 格中 f3、f5 的模型/truth 比（对数 y），格按 truth f3 从大到小排列。"
              "B0/B0φ 的尾部系统性偏薄（f3 中位比 0.26/0.28，f5 多数格模型为 0），B0e 与 truth"
              "相当（f3 中位比 1.05）。B0φ 只改各格中位数，尾部仍是同一个高斯，故 f3/f5 超出格数"
              "与 B0 相同（决策备忘录 4a）。"),
        status_label="T7b S6 v1.2，val（B′）；B0 占位，非最终",
        revision="图注补 B0 与 B0phi 的 C1 计数相同的原因；新增逐格 f3 比较表 3_09",
    )
    for _m in MODELS:
        f1.src(EVAL % (_m, "val"),
               "evaluations.Bprime.evaluation.C1.cells[*].{cell_key,f3,f5}.{truth,model}",
               "S6 C1 中间结果")
    c1 = {m: {c["cell_key"]: c for c in s6(m)["C1"]["cells"]} for m in MODELS}
    order = sorted(c1["B0"].keys(),
                   key=lambda k: c1["B0"][k]["f3"]["truth"], reverse=True)
    x = np.arange(len(order))
    fig, axes = f1.figure("full", 2, 1, sharex=True)

    styles = {
        "B0": dict(marker="o", ls="-", mfc=COL["B0"], mec=COL["B0"], ms=4.5, lw=1.2),
        "B0phi": dict(marker="s", ls="-", mfc=COL["B0phi"], mec=COL["B0phi"], ms=4.5, lw=1.2),
        "B0e": dict(marker="D", ls="-", mfc=COL["B0e"], mec=COL["B0e"], ms=4.2, lw=1.2),
        "B5": dict(marker="D", ls="--", mfc="none", mec=COL["B5"], ms=5.0, lw=1.0),
    }

    # f3 panel
    ax = axes[0]
    for m in MODELS:
        y = np.array([c1[m][k]["f3"]["model"] / c1[m][k]["f3"]["truth"] for k in order])
        ax.plot(x, y, color=COL[m], label=LBL[m], zorder=3, **styles[m])
    ax.set_yscale("log")
    ax.set_ylim(0.015, 5.0)
    ax.axhline(1.0, color="0.55", lw=1.0, ls="--", zorder=1)
    ax.set_ylabel("model / truth ($f_3$)", fontsize=11.5)
    ax.set_title(r"$f_3$: model / truth per D4 cell (40 cells, ordered by truth $f_3$, high $\rightarrow$ low)",
                 fontsize=11.5, loc="left")

    # f5 panel
    ax = axes[1]
    zero_counts = {}
    for m in MODELS:
        vals = np.array([c1[m][k]["f5"]["model"] for k in order])
        den = np.array([c1[m][k]["f5"]["truth"] for k in order])
        good = den > 0
        y = np.full(len(order), np.nan)
        y[good] = vals[good] / den[good]
        zero_counts[m] = int(np.sum(good & (vals <= 0)))
        floor = 0.0035
        ax.plot(x[good & (vals > 0)], y[good & (vals > 0)], color=COL[m], zorder=3, **styles[m])
        zz = good & (vals <= 0)
        if zz.any():
            ax.plot(x[zz], np.full(zz.sum(), floor), ls="none", marker="v", ms=5,
                    mfc="none", mec=COL[m], mew=1.2, zorder=4)
    ax.set_yscale("log")
    ax.set_ylim(0.002, 5.0)
    ax.axhline(1.0, color="0.55", lw=1.0, ls="--", zorder=1)
    ax.set_ylabel("model / truth ($f_5$)", fontsize=11.5)
    ax.set_title(r"$f_5$: model / truth per D4 cell (34 cells with truth $f_5>0$)"
                 "\nzeros (model): B0 %d, B0$\\phi$ %d, B0e %d, B5 %d"
                 " — open $\\nabla$ at $3.5\\times10^{-3}$; 6 cells with truth $f_5=0$ omitted"
                 % (zero_counts["B0"], zero_counts["B0phi"], zero_counts["B0e"], zero_counts["B5"]),
                 fontsize=11.5, loc="left")
    axes[1].set_xlabel("D4 cell (ordered by truth $f_3$)", fontsize=12)

    axes[1].set_xticks(x[::2])
    axes[1].set_xticklabels([_short_cell(k) for k in order][::2], rotation=90, fontsize=11)
    axes[1].set_xticks(x, minor=True)
    axes[1].set_xlim(-0.8, len(order) - 0.2)

    handles = [Line2D([], [], color=COL[m], **{k: v for k, v in styles[m].items() if k != "ls"},
                      ls=styles[m]["ls"], label=LBL[m]) for m in MODELS]
    fig.legend(handles=handles, loc="outside upper center", ncol=4, fontsize=11, frameon=False)
    fig.supxlabel(
        "B0$\phi$ shifts only each cell's median; the tail is the same Gaussian, hence f3/f5 exceed counts equal B0's.\n"
        "Per-cell differences: table 3_09 (decision memo 4a).",
        x=0.012, ha="left", va="bottom", fontsize=11, color="0.35")
    f1.save(fig, "3_03_tail_ratio_by_cell")


# ====================================================================== 3_09
def tab_309():
    c1 = {m: {c["cell"]: c for c in s6(m)["C1"]["cells"]} for m in ("B0", "B0phi")}
    order = sorted(c1["B0"])
    d3 = np.array([c1["B0phi"][i]["f3"]["model"] - c1["B0"][i]["f3"]["model"]
                   for i in order])
    d5 = np.array([c1["B0phi"][i]["f5"]["model"] - c1["B0"][i]["f5"]["model"]
                   for i in order])
    n3 = int(np.sum(d3 == 0.0))
    n5 = int(np.sum(d5 == 0.0))
    f1.begin(
        "3_09", kind="tab",
        title_zh="B0 与 B0φ 的逐格 f3/f5 差（40 个 D4 格）",
        ppt=PPT,
        note=("B0φ 只改各格 median、尾部仍是同一个高斯，所以 C1 的 f3/f5 超出格数与 B0 相同"
              "（决策备忘录 4a）；本表给出 40 个 D4 格内两者 f3、f5 的逐格差（B0φ − B0）及"
              " min/max/中位数，确认逐格数值并不完全相同（f3 %d 格、f5 %d 格差为 0）。"
              % (n3, n5)),
        status_label="T7b S6 v1.2，val（B′）；B0 占位，非最终",
    )
    for _m in ("B0", "B0phi"):
        f1.src(EVAL % (_m, "val"),
               "evaluations.Bprime.evaluation.C1.cells[*].{cell,cell_key,f3.model,f5.model}",
               "S6 C1 逐格 f3/f5（B′，模型 A 半）")
    headers = ["D4 格", "cell_key", "f3 B0", "f3 B0φ", "Δf3 (B0φ−B0)",
               "f5 B0", "f5 B0φ", "Δf5 (B0φ−B0)"]
    out = [
        ["统计: 最小", "—", "—", "—", "%.6f" % d3.min(), "—", "—", "%.6f" % d5.min()],
        ["统计: 最大", "—", "—", "—", "%.6f" % d3.max(), "—", "—", "%.6f" % d5.max()],
        ["统计: 中位数", "—", "—", "—", "%.6f" % float(np.median(d3)), "—", "—",
         "%.6f" % float(np.median(d5))],
        ["统计: 差为 0 的格数", "—", "—", "—", "%d/40" % n3, "—", "—", "%d/40" % n5],
    ]
    for i in order:
        a, b = c1["B0"][i], c1["B0phi"][i]
        out.append([i, a["cell_key"],
                    "%.6f" % a["f3"]["model"], "%.6f" % b["f3"]["model"],
                    "%.6f" % (b["f3"]["model"] - a["f3"]["model"]),
                    "%.6f" % a["f5"]["model"], "%.6f" % b["f5"]["model"],
                    "%.6f" % (b["f5"]["model"] - a["f5"]["model"])])
    f1.save_table("3_09_b0_vs_b0phi_cell_diff", headers, out,
                  caption=("表 3_09 B0 与 B0φ 在 val（口径 B′）40 个 D4 格上的 f3、f5 逐格值及差"
                           "（B0φ − B0）。前 4 行为统计量（min、max、中位数、差为 0 的格数），"
                           "其后按 D4 格编号给出 40 行明细。两者 C1 的 f3/f5 超格计数相同（见 "
                           "3_04），但逐格数值并不完全相同：f3 有 %d 格、f5 有 %d 格差为 0。"
                           "B0φ 只改各格 r_k 中位数，尾部仍是同一个高斯（决策备忘录 4a）。"
                           % (n3, n5)))


# ====================================================================== 3_04
def tab_304():
    f1.begin(
        "3_04", kind="tab",
        title_zh="四个基线在 val 上的 C1–C4 与速度（口径 B′）+ 第一层门槛",
        ppt=PPT,
        note=("四个基线在 val（口径 B′）上的 C1–C4 超格计数、C4 z 统计与 C6 吞吐，末行为 §6.1"
              " 第一层门槛。B0φ 在 C2 上最好（3/8 组通过），B0e 在 C1/C3/C4 上最好；B5 的 C1–C4 "
              "与 B0e 完全相同（J7 恒等）。"),
        status_label="T7b S6 v1.2；B0 占位；S7b 稳态测速未产出",
    )
    f1.src(VAL, "rows[0..3].{C1,C2,C3,C4}", "val 集 S6 汇总（B′）")
    f1.src(SPEED, "models.<B0|B0phi|B0e|B5>.c6.{cpu_mu_per_s,gpu_mu_per_s,verdict}",
           "S6 测速（带 idle 检查）")
    f1.src(PREREG, "§6.1 第一层门槛", "PREREG_G2 v1.2")

    val = jload(VAL)
    sp = jload(SPEED)
    rows = {}
    for r in val["rows"]:
        rows[r["model"]] = r
    headers = ["基线", "C1 f3 超格 (/40)", "C1 f5 超格 (/40)", "C2 通过 /8",
               "C3 超格 (/40)", "C4 z 中位", "C4 z 最大",
               "CPU [μ/s]", "GPU [μ/s]", "C6 判定"]
    out = []
    for m in MODELS:
        r = rows[m]
        c6 = sp["models"][m]["c6"]
        out.append([LBL[m], r["C1"]["n_cells_exceed_f3"], r["C1"]["n_cells_exceed_f5"],
                    "%d/8" % r["C2"]["n_groups_pass"], r["C3"]["n_cells_exceed"],
                    "%.2f" % r["C4"]["z_median"], "%.2f" % r["C4"]["z_max"],
                    "%.2e" % c6["cpu_mu_per_s"], "%.2e" % c6["gpu_mu_per_s"],
                    c6["verdict"]])
    out.append(["第一层门槛（相对最好基线, §6.1）", "≤ 1", "≤ 1", "≥ 6", "≤ 2", "≤ 2", "—",
                "≥ 1e5", "≥ 1e6", "—"])
    f1.save_table("3_04_baseline_val_metrics", headers, out,
                  caption=("表 3_04 四个基线在 val 集（口径 B′，模型 A 半 vs truth B 半）上的 C1–C4 与 "
                           "C6 速度；末行为 PREREG_G2 v1.2 §6.1 第一层门槛（相对最好基线：C1 f3/f5 "
                           "最好均为 2，故门槛为 ≤1；C3 最好为 0，故 ≤2）。B5 的 C1–C4 与 B0e 相同"
                           "（J7 恒等）。"))


# ====================================================================== 3_05
def tab_305():
    f1.begin(
        "3_05", kind="tab",
        title_zh="跨过程（12354–12357）上各基线的 C1–C4",
        ppt=PPT,
        note=("跨过程数据集 12354–12357（口径 B′，仅评估）上四个基线的 C1–C4。相对 val，尾部超格"
              "数普遍增加，C2 仅 B0φ 在前向组偶有通过；B0e 在 C1/C3 上仍是最好者。"),
        status_label="T7b S6 跨过程（B′）；B0 占位，非最终",
    )
    f1.src(CROSS, "rows[0..15].{dataset,model,C1,C2,C3,C4}", "跨过程 S6 汇总（B′）")
    cp = jload(CROSS)
    headers = ["数据集", "基线", "n_rows", "C1 f3 超格 (/40)", "C1 f5 超格 (/40)",
               "C2 通过 /8", "C3 超格 (/40)", "C4 z 中位", "C4 z 最大"]
    out = []
    for r in cp["rows"]:
        out.append([r["dataset"], LBL[r["model"]], r["n_rows"],
                    r["C1"]["n_cells_exceed_f3"], r["C1"]["n_cells_exceed_f5"],
                    "%d/8" % r["C2"]["n_groups_pass"], r["C3"]["n_cells_exceed"],
                    "%.2f" % r["C4"]["z_median"], "%.2f" % r["C4"]["z_max"]])
    f1.save_table("3_05_baseline_crossprocess_metrics", headers, out,
                  caption=("表 3_05 跨过程数据集 12354–12357（口径 B′，仅评估）上四个基线的 C1–C4。"
                           "B5 与 B0e 的数值逐项相同（J7 恒等）。"))


# ====================================================================== 3_06
def fig_306():
    f1.begin(
        "3_06", kind="fig",
        title_zh="基线吞吐：S6 测法（带 idle 检查）与旧测法",
        ppt=PPT,
        note=("S6 现行测速（batch=10⁶，带 idle 检查）下四个基线的 CPU/GPU 吞吐；虚线为 C6 门槛"
              " 10⁵/10⁶ μ/s。所有基线的 CPU、GPU 均远高于门槛；B0 的无 idle 检查旧测法读数"
              "（2.9×10⁷）约为带检查读数的 4–5 倍，v1.2 稳态规程（S7b）尚未产出。"),
        status_label="S6 带 idle 检查读数（保守）；S7b 稳态规程未产出",
    )
    f1.src(SPEED, "models.<B0|B0phi|B0e|B5>.c6.{cpu_mu_per_s,gpu_mu_per_s,verdict}",
           "S6 测速协议：batch 1e6，warmup 3，repeat 5，取中位数")
    f1.src(SPEED, "idle_check.{mean_cpu_pct,max_cpu_pct,threshold_pct,passed}",
           "idle 检查（阈值 20%）")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/speed_b0_noidle.json", "B0 ort_cpu (mu_per_s, median_s)",
           "旧测法：同一脚本、无 idle 检查（仅 B0）")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/speed_b0_idle.json", "B0 ort_cpu (mu_per_s, median_s)",
           "旧测法：同一脚本、带 idle 检查（仅 B0）")

    sp = jload(SPEED)
    cpu = [sp["models"][m]["c6"]["cpu_mu_per_s"] for m in MODELS]
    gpu = [sp["models"][m]["c6"]["gpu_mu_per_s"] for m in MODELS]
    noidle = jload("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/speed_b0_noidle.json")
    b0_noidle = noidle["models"]["B0"]["ort_cpu"]["mu_per_s"]

    fig, ax = f1.figure("full")
    x = np.arange(len(MODELS))
    w = 0.36
    ax.bar(x - w / 2, cpu, w, color=[COL[m] for m in MODELS],
           edgecolor="k", linewidth=0.7)
    ax.bar(x + w / 2, gpu, w, color=[COL[m] for m in MODELS],
           edgecolor="k", linewidth=0.7, hatch="///", alpha=0.55)
    for xi, v in zip(x - w / 2, cpu):
        ax.text(xi, v * 1.12, "%.1e" % v, rotation=90, ha="center", va="bottom", fontsize=11)
    for xi, v in zip(x + w / 2, gpu):
        ax.text(xi, v * 1.12, "%.1e" % v, rotation=90, ha="center", va="bottom", fontsize=11)

    ax.set_yscale("log")
    ax.set_ylim(4e4, 4e9)
    ax.set_xticks(x)
    ax.set_xticklabels([LBL[m] for m in MODELS])
    ax.set_xlim(-0.62, 4.28)
    ax.set_ylabel(r"throughput [$\mu$/s]", fontsize=12.5)
    ax.set_xlabel("baseline", fontsize=12.5)

    for yline, lab in ((1e5, "C6 CPU floor\n$10^5$ $\\mu$/s"),
                       (1e6, "C6 GPU floor\n$10^6$ $\\mu$/s")):
        ax.axhline(yline, color="0.35", lw=1.0, ls="--", zorder=1)
        ax.annotate(lab, xy=(3.52, yline), xytext=(3.64, yline),
                    ha="left", va="center", fontsize=11, color="0.25",
                    arrowprops=dict(arrowstyle="-", color="0.45", lw=0.8,
                                    shrinkA=0, shrinkB=0))

    p_no = ax.plot([-0.50], [b0_noidle], marker="o", ms=8.5, mfc="none", mec="0.25",
                   ls="none", mew=1.3)[0]

    handles = [
        Patch(facecolor="0.62", edgecolor="k", linewidth=0.7,
              label="CPU (ORT, idle check)"),
        Patch(facecolor="0.62", edgecolor="k", linewidth=0.7, hatch="///", alpha=0.55,
              label="GPU (torch CUDA)"),
        Line2D([], [], color="0.25", marker="o", ms=8.5, mfc="none", mec="0.25",
               ls="none", mew=1.3, label="B0 CPU, no idle check (old probe)"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, fontsize=11,
               frameon=False, handlelength=2.2, columnspacing=1.8, handletextpad=0.6)
    fig.supxlabel(
        "S6 protocol: batch $10^6$, idle check, median of 5 runs\n"
        "old no-idle B0 probe (circle) = %.1e $\\mu$/s; "
        "v1.2 steady-state (S7b) pending" % b0_noidle,
        x=0.012, ha="left", va="bottom", fontsize=11, color="0.35")
    # keep >=30 px white margin on the right edge (layout rect, in figure fraction)
    fig.get_layout_engine().set(rect=(0.0, 0.0, 0.989, 1.0))
    f1.save(fig, "3_06_baseline_speed")


# ====================================================================== 3_07
def tab_307():
    f1.begin(
        "3_07", kind="tab",
        title_zh="G2 判据一览：C1–C6 的定义与两层门槛",
        ppt=PPT,
        note=("G2 判据 C1–C6 的定义与第一层（相对最好基线）、第二层（绝对）门槛。第一层用于判断"
              "相对最好基线是否足够（否则交付可用基线），第二层是绝对通过线；第二层另要求三个"
              "种子的判决一致，否则记 unstable。"),
        status_label="PREREG_G2 v1.2（2026-11-06）",
    )
    f1.src(PREREG, "§4.2 C1–C6 定义；§5 模型选择；§6.1 第一层门槛；§6.2 第二层阈值",
           "预注册文档 v1.2")
    headers = ["判据", "定义（PREREG_G2 v1.2 §4.2）",
               "第一层门槛（相对最好基线, §6.1）", "第二层绝对阈值（§6.2）"]
    rows = [
        ["C1 尾部",
         "逐格 Δf3 = f3(模型 A) − f3(truth B)；f3/f5 以该格 truth 中位数与 σ68 为尺度；|z|>3 记该格"
         "超格，f3、f5 分别计数（40 格）",
         "f3、f5 各自 ≤ 最好基线超格数的 50%（基线为 0 时必须为 0）",
         "f3、f5 各 ≤ 4/40"],
        ["C2 φ 结构",
         "8 组（4 个 |η| 粗 bin × 2 电荷）× 12 个 φ bin，Δ = 中位 r_k(模型) − 中位 r_k(truth)，"
         "χ² = Σ((Δ−μ0)/s0)²，ndf = 12；统计 χ²/ndf ≤ 2 的组数",
         "≥ 6/8 组 χ²/ndf ≤ 2",
         "8 组全部 χ²/ndf ≤ 2"],
        ["C3 核心",
         "逐格偏移 (med_model−med_truth)/σ68_truth 与宽度比 σ68_model/σ68_truth（r_k）；"
         "任一 |z|>3 记该格超格",
         "≤ 最好基线超格数 + 2",
         "40 格全部 |z| ≤ 3"],
        ["C4 3D 形状",
         "逐格 3D 残差的无偏 MMD²（每侧 ≤5000 点，高斯核）；50 次置换给零分布；报 40 格 z 的"
         "中位数与最大值",
         "z 中位数 ≤ 2",
         "z 中位数 ≤ 1 且 z 最大值 ≤ 5"],
        ["C5 跨过程",
         "在 12354–12357 上重复 C1–C4（口径 B′，仅评估）",
         "12355/12356/12357 上：C1、C3 超格数 ≤ B0；C2 通过组数 ≥ B0；C4 z 中位数 ≤ B0",
         "12354–12357 上不劣于第二层最好基线"],
        ["C6 速度",
         "ONNX，batch = 10⁶；CPU = ORT 默认线程，GPU = ORT CUDA 或 torch CUDA 取更快；单位 μ/s",
         "CPU ≥ 10⁵ μ/s 且 GPU ≥ 10⁶ μ/s",
         "同左（CPU ≥ 10⁵、GPU ≥ 10⁶ μ/s）"],
    ]
    f1.save_table("3_07_g2_criteria_and_thresholds", headers, rows,
                  caption=("表 3_07 G2 判据 C1–C6 的定义与两层门槛（PREREG_G2 v1.2 §4.2/§5/§6.1/§6.2）。"
                           "第一层判决：全部通过 = pass；C1/C2 或 C4/C5 不通过 = 不明显（交付满足 "
                           "C3、C6 的最好第一层基线）；C3 或 C6 不通过 = 不可用。第二层另要求用种子 "
                           "20261107、20261108 重训，三次判决一致，否则记 unstable。"))


# ====================================================================== 3_08
def fig_308():
    path = ROOT / S9
    snap = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(path)))
    now = time.strftime("%Y-%m-%d %H:%M")
    data, err = None, None
    for _ in range(2):
        try:
            data = jload(S9)
            break
        except Exception as exc:  # training process may be mid-write
            err = exc
            time.sleep(0.6)
    if data is None:
        f1.skip("3_08", "S9_training.json 解析失败（训练进程增量写盘），已重试一次：%s" % err,
                title_zh="T7b S9 训练曲线", ppt=PPT, kind="fig")
        return
    cfgs = data["configs"]
    cnf = [k for k in sorted(cfgs, key=lambda s: (len(s), s))
           if cfgs[k].get("config", {}).get("family") == "cnf"]
    n_cfm = len(cfgs) - len(cnf)
    f1.begin(
        "3_08", kind="fig",
        title_zh="T7b S9 训练曲线（cNF，快照）",
        ppt=PPT,
        note=("T7b S9 cNF 训练快照：%d 个 cNF 配置已全部完成（%d 个 CFM 配置仍在训练，其 loss 定义与 cNF 不同，"
              "未画入本图）。asinh 与非 asinh 分面板，纵轴为各配置 val 损失相对自身最小值的差（同面板内可比）。"
              "30 epoch 内 val 损失下降 0.021–0.029（cNF 各配置最佳 epoch 均为 29），配置间差异小、曲线接近平坦；"
              "两种目标的绝对 NLL 不可跨面板比较。" % (len(cnf), n_cfm)),
        status_label="S9 训练快照 %s（读取 %s）；cNF %d/%d 完成，CFM %d 个配置进行中（loss 定义不同，未画）"
                     % (snap, now, len(cnf), len(cnf), n_cfm),
        revision="3_08 按 asinh/非 asinh 分面板，纵轴改为 val 损失相对该配置最小值；原混画版保留为 _v1",
    )
    f1.src(S9, "configs.<name>.history[*].{epoch,train_loss,val_loss}",
           "S9 训练日志快照（训练进行中，文件增量写入）")
    f1.src(S9, "configs.<name>.{family,config.asinh,config.transforms,config.width,epochs_run,best_epoch}",
           "配置选择与颜色/图例；只画 family=cnf")
    f1.src(S9, "protocol.{max_epochs,early_stopping,seed,batch}", "训练协议")

    fig, axes = f1.figure("full", 1, 2)
    names_all = cnf
    cmap = {name: f1.CYCLE[i % len(f1.CYCLE)] for i, name in enumerate(names_all)}
    panels = [("cNF — no asinh", [k for k in names_all if not cfgs[k]["config"]["asinh"]]),
              ("cNF — asinh", [k for k in names_all if cfgs[k]["config"]["asinh"]])]
    for ax, (title, names) in zip(axes, panels):
        for name in names:
            c = cfgs[name]
            h = c["history"]
            ep = np.array([e["epoch"] for e in h])
            tr = np.array([e["train_loss"] for e in h])
            va = np.array([e["val_loss"] for e in h])
            vmin = float(va.min())
            colr = cmap[name]
            cf = c["config"]
            lab = "%s: %d×%d" % (name, cf["transforms"], cf["width"])
            ax.plot(ep, va - vmin, color=colr, ls="-", lw=1.8, label=lab)
            ax.plot(ep, tr - vmin, color=colr, ls=(0, (3, 2)), lw=1.1, alpha=0.85)
        ax.axhline(0.0, color="0.65", lw=0.8, zorder=0)
        ax.set_ylim(bottom=-0.002)
        ax.set_title(title + " (" + ", ".join(names) + ")", fontsize=12)
        ax.set_xlabel("epoch", fontsize=12.5)
        ax.set_xlim(0.5, max(len(cfgs[n]["history"]) for n in names_all) + 0.5)
        ax.grid(False)
    axes[0].set_ylabel(r"loss $-$ min(val loss)", fontsize=12.5)

    handles = []
    for name in names_all:
        cf = cfgs[name]["config"]
        handles.append(Line2D([], [], color=cmap[name], lw=1.8,
                              label="%s: %d×%d%s" % (name, cf["transforms"], cf["width"],
                                                     ", asinh" if cf["asinh"] else "")))
    handles.append(Line2D([], [], color="0.3", ls="-", lw=1.8, label="solid: val"))
    handles.append(Line2D([], [], color="0.3", ls=(0, (3, 2)), lw=1.2, label="dashed: train"))
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=11, frameon=False)
    fig.suptitle("T7b S9 cNF training — snapshot %s, %d cNF configs%s\n"
                 "y = loss − min(val loss) per config; solid: val, dashed: train; "
                 "absolute NLL differs between panels"
                 % (snap, len(names_all), " (CFM running, not shown)" if n_cfm else ""), fontsize=11.5)
    f1.save(fig, "3_08_s9_training_curves")


# ====================================================================== main
ITEMS = [
    ("3_01", fig_301, "fig", "truth 残差分布示例"),
    ("3_02", fig_302, "fig", "φ 结构对比"),
    ("3_03", fig_303, "fig", "尾部比例 f3/f5"),
    ("3_04", tab_304, "tab", "四个基线的 val 指标与速度"),
    ("3_05", tab_305, "tab", "跨过程各基线 C1–C4"),
    ("3_06", fig_306, "fig", "基线吞吐"),
    ("3_07", tab_307, "tab", "G2 判据与门槛"),
    ("3_08", fig_308, "fig", "S9 训练曲线"),
    ("3_09", tab_309, "tab", "B0 vs B0φ 逐格 f3/f5 差"),
]


def main():
    t0 = time.time()
    only = set(sys.argv[1:])  # optional item ids, e.g. "fig1_ch3.py 3_01"
    items = [it for it in ITEMS if not only or it[0] in only]
    for item_id, fn, kind, title in items:
        t1 = time.time()
        print("[%s] %s ..." % (item_id, title))
        f1.guard(item_id, fn, title_zh=title, ppt=PPT, kind=kind)
        print("     %.1f s" % (time.time() - t1))
    print("total %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
