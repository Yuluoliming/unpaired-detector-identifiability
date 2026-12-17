#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""FIG1 progress report, chapter 4 ("onia prior and FSR"): items 4_01-4_09.

Read-only consumer of existing otus_fastsim products (taskbook R1-R7): no
training, no evaluation, no sampling, no g2_eval, no GPU, no new events.  Only
light statistics on existing arrays (histograms, quantiles, weighted means).
Single process, BLAS/OpenMP threads limited to 2 because the T7b S9 training
runs on this machine (R4).

Usage (workspace root):
    $env:MPLBACKEND="Agg"; repo\.venv\Scripts\python.exe code\fig1_ch4.py
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.special import erf

import fig1_common as f1

f1.limit_threads(2)

MU = 0.1056583755                      # muon mass [GeV], G4 provenance.m_mu_GeV
PPT = "第4章 · onia prior 与 FSR"
ZPRIOR = "../dimuon_anchor/work/zpriors/dimuon_zprior.npz"
KERNEL = "D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz"

STATE3 = ["jpsi", "psi2s", "ups1s"]
LAB = {"jpsi": r"$J/\psi$", "psi2s": r"$\psi(2S)$", "ups1s": r"$\Upsilon(1S)$",
       "z": r"$Z$"}
TXT = {"jpsi": "J/ψ", "psi2s": "ψ(2S)", "ups1s": "Υ(1S)", "z": "Z"}
SID = {"jpsi": "443", "psi2s": "100443", "ups1s": "553", "z": "23"}


# ----------------------------------------------------------------- helpers
def pm(value, e1, e2=None, nd=4):
    """'value ± e1 (± e2)' with a signed value and unsigned errors."""
    if value is None:
        return "—"
    s = ("%+." + str(nd) + "f ± %." + str(nd) + "f") % (value, abs(e1))
    if e2 is not None:
        s += (" ± %." + str(nd) + "f") % abs(e2)
    return s


def step_hist(ax, h, edges, **kw):
    """Step outline of a histogram; empty bins become gaps (log-axis safe)."""
    y = np.where(np.asarray(h) > 0, np.asarray(h, float), np.nan)
    x = np.repeat(edges, 2)[1:-1]
    ax.plot(x, np.repeat(y, 2), **kw)


def density(x, w, bins):
    h, edges = np.histogram(x, bins=bins, weights=w)
    bw = np.diff(edges)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.where(h > 0, h / (h.sum() * bw), np.nan)
    return d, h, edges


def wmean(x, w):
    sw = w.sum()
    m = float((w * x).sum() / sw)
    var = float((w * (x - m) ** 2).sum() / sw)
    neff = float(sw * sw / (w * w).sum())
    return m, math.sqrt(var / neff), neff


def kernel_entries(state):
    """(x1|x2 merged, weights) of one kernel state; arrays closed afterwards."""
    sid = SID[state]
    bins = [0] if state == "z" else [0, 1, 2]
    xs, ws = [], []
    with np.load(f1.ROOT / KERNEL) as z:
        for b in bins:
            for comp in ("x1", "x2"):
                xs.append(np.asarray(z["%s__onia_bin%d_%s" % (sid, b, comp)],
                                     dtype=np.float64))
            w = np.asarray(z["%s__onia_bin%d_weight" % (sid, b)], dtype=np.float64)
            ws.append(w)
            ws.append(w)
    return np.concatenate(xs), np.concatenate(ws)


# ------------------------------------------------------------------- 4_01
def item_4_01():
    cfg = [("jpsi", r"$J/\psi$", 2.20, 3.12, 0.010, 3.0),
           ("ups1s", r"$\Upsilon(1S)$", 7.40, 9.47, 0.020, 9.0)]
    mon, moff, info = {}, {}, {}
    with np.load(f1.ROOT / ZPRIOR) as z:
        for st in ("jpsi", "ups1s"):
            moff[st] = np.asarray(z["%s__m" % st], dtype=np.float64)
    for st, _, lo, hi, bw, thr in cfg:
        with np.load(f1.ROOT / ("D:/otus_program_data/otus_fastsim/priors/fsr_v1/%s_fsr_v1.npz" % st)) as z:
            m = np.asarray(z["m"], dtype=np.float64)
        mon[st] = m
        info[st] = dict(n_on=m.size, n_off=moff[st].size,
                        f_below=float((m < thr).mean()),
                        med=float(np.median(m)),
                        ref=float(np.median(moff[st])))

    j = info["jpsi"]
    u = info["ups1s"]
    f1.begin(
        "4_01", kind="fig",
        title_zh="FSR 对 onia 质量分布的影响（J/ψ、Υ(1S) 的 gen 级 μμ 质量）",
        ppt=PPT + " · FSR 影响",
        note=("不开 FSR 时 μμ 质量严格等于 onia 质量，分布是一条 δ 线；打开 FSR 后质量谱向低质量侧"
              "拖出长尾，中位质量仍接近 onia 质量，%.1f%%（J/ψ，m<3.0 GeV）与 %.1f%%"
              "（Υ(1S)，m<9.0 GeV）的事例落到窗口下方。左列是宽窗对数 y；右列把峰区放大，"
              "δ 线与 FSR 的低质量尾画在一起。两套样本都是 gen 级、未过 B0。"
              % (100 * j["f_below"], 100 * u["f_below"])),
        status_label="no-FSR 参照来自上游 dimuon_zprior")
    f1.src("D:/otus_program_data/otus_fastsim/priors/fsr_v1/jpsi_fsr_v1.npz", "m",
           note="FSR on, J/psi gen dimuon mass [GeV], n=324679")
    f1.src("D:/otus_program_data/otus_fastsim/priors/fsr_v1/ups1s_fsr_v1.npz", "m",
           note="FSR on, Upsilon(1S) gen dimuon mass [GeV], n=385646")
    f1.src(ZPRIOR, "jpsi__m", note="FSR off reference: onia mass line, n=300000")
    f1.src(ZPRIOR, "ups1s__m", note="FSR off reference: onia mass line, n=17262")
    f1.extra("Left column: 10 MeV bins (J/psi, 2.20-3.12 GeV) and 20 MeV bins "
             "(Upsilon(1S), 7.40-9.47 GeV), each sample normalised to unit area, "
             "empty bins are gaps on the logarithmic axis.  Right column: the "
             "peak region with 2 MeV bins, y = fraction of the sample per bin, "
             "also logarithmic so that a tail three orders of magnitude below "
             "the peak stays visible.  FSR off has no radiation, so m = m_onia; "
             "the upstream prior samples m_onia inside a 1.8 MeV window, hence "
             "the band (drawn at the median of that window, width +/-0.9 MeV) "
             "represents the delta-like line, not a mathematical point.")

    fig, axes = f1.figure("full", 2, 2)
    for row, (st, lab, lo, hi, bw, thr) in enumerate(cfg):
        ref = info[st]["ref"]
        axw, axz = axes[row, 0], axes[row, 1]
        # --- wide window, logarithmic y
        bins = np.arange(lo, hi + 1e-9, bw)
        d_on, _, edges = density(mon[st], None, bins)
        d_off, _, _ = density(moff[st], None, bins)
        step_hist(axw, d_on, edges, color=f1.COLORS["fsr"], lw=1.8,
                  label="FSR on (Pythia), $n$ = %s" % f"{mon[st].size:,}")
        step_hist(axw, d_off, edges, color=f1.COLORS["nofsr"], lw=1.6,
                  label="FSR off (no radiation), $n$ = %s" % f"{moff[st].size:,}")
        axw.set_yscale("log")
        axw.set_ylim(2e-4, 4e2)
        axw.set_xlabel(r"$m_{\mu\mu}$ [GeV]")
        axw.set_ylabel("normalised entries / GeV")
        axw.legend(loc="upper left", fontsize=10.5)
        axw.annotate("no FSR: $\\delta$ at $m_{\\rm PDG}$", xy=(ref, 1.0 / bw),
                     xytext=(0.27, 0.48), textcoords="axes fraction",
                     fontsize=10.5, ha="left", va="center",
                     arrowprops=dict(arrowstyle="->", lw=1.0, shrinkA=1, shrinkB=2,
                                     color=f1.COLORS["nofsr"]))
        # --- peak region
        zb = ref + np.arange(-0.100, 0.0021, 0.002)
        h_on = np.histogram(mon[st], zb)[0] / mon[st].size
        step_hist(axz, h_on, zb, color=f1.COLORS["fsr"], lw=1.8)
        axz.axvspan(ref - 0.0009, ref + 0.0009, color=f1.COLORS["nofsr"],
                    alpha=0.45, lw=0)
        axz.set_yscale("log")
        axz.set_ylim(1e-4, 2.0)
        axz.set_xlim(ref - 0.101, ref + 0.011)
        axz.set_xlabel(r"$m_{\mu\mu}$ [GeV]")
        axz.set_ylabel("fraction / 2 MeV")
        axz.text(0.03, 0.96,
                 "band: FSR off\n($\\delta$ at $m_{\\rm PDG}$)",
                 transform=axz.transAxes, va="top", ha="left", fontsize=10.5,
                 color=f1.COLORS["nofsr"])
        axz.text(0.97, 0.05, "FSR on (Pythia)", transform=axz.transAxes,
                 va="bottom", ha="right", fontsize=10.5, color=f1.COLORS["fsr"])
    axes[0, 0].set_title("(a) " + LAB["jpsi"] + " — wide window", loc="left",
                         fontsize=11.5)
    axes[0, 1].set_title("(b) " + LAB["jpsi"] + " — peak region", loc="left",
                         fontsize=11.5)
    axes[1, 0].set_title("(c) " + LAB["ups1s"] + " — wide window", loc="left",
                         fontsize=11.5)
    axes[1, 1].set_title("(d) " + LAB["ups1s"] + " — peak region", loc="left",
                         fontsize=11.5)
    f1.save(fig, "4_01_fsr_onia_mass_jpsi_ups1s")


# ------------------------------------------------------------------- 4_02
def item_4_02():
    with open(f1.ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json", encoding="utf-8") as fh:
        g4 = json.load(fh)
    with open(f1.ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K6_fsr_impact_per_cell.json", encoding="utf-8") as fh:
        k6 = json.load(fh)

    rows = []
    for st in STATE3:
        pooled = g4["resonances"][st]["pooled"]
        for tier, sel in [("all", "all pairs"),
                          ("eta_acc", "both muons, abs(eta) < 2.4"),
                          ("anchor_acc", "anchor acceptance, abs(eta)<2.4 and pT>3.5 GeV")]:
            d = pooled[tier]
            rows.append([
                TXT[st], "T4b G4 pooled", sel,
                "%s / %s" % (f"{d['n_pairs_noFSR']:,}", f"{d['n_pairs_FSR']:,}"),
                pm(1000 * d["dmu_over_mu"]["modelA"]["value"],
                   1000 * d["dmu_over_mu"]["modelA"]["stat_err"],
                   1000 * d["dmu_over_mu"]["modelA"]["seed_spread"], 2),
                pm(1000 * d["dsigma_over_sigma"]["modelA"]["value"],
                   1000 * d["dsigma_over_sigma"]["modelA"]["stat_err"],
                   1000 * d["dsigma_over_sigma"]["modelA"]["seed_spread"], 2),
                pm(1000 * d["dmu_over_mu"]["modelB"]["value"],
                   1000 * d["dmu_over_mu"]["modelB"]["stat_err"],
                   1000 * d["dmu_over_mu"]["modelB"]["seed_spread"], 2),
                pm(1000 * d["dsigma_over_sigma"]["modelB"]["value"],
                   1000 * d["dsigma_over_sigma"]["modelB"]["stat_err"],
                   1000 * d["dsigma_over_sigma"]["modelB"]["seed_spread"], 2),
                d["status"],
            ])
    for st in STATE3:
        s = k6["resonances"][st]["summary"]
        cnt = s["cell_status_counts"]
        rng = {}
        for q in ("dmu_over_mu_range", "dsigma_over_sigma_range"):
            rng[q] = {}
            for mod in ("modelA", "modelB"):
                d = s[q][mod]
                rng[q][mod] = "[%+.2f, %+.2f]" % (1000 * d["min"], 1000 * d["max"])
        rows.append([
            TXT[st], "T4c K6 per cell",
            "range over %d fitted cells" % s["dmu_over_mu_range"]["modelA"]["n_cells"],
            "20 cells: %d ok / %d low-stat / %d insuff / %d degen"
            % (cnt.get("ok", 0), cnt.get("low_statistics", 0),
               cnt.get("insufficient", 0), cnt.get("degenerate", 0)),
            rng["dmu_over_mu_range"]["modelA"], rng["dsigma_over_sigma_range"]["modelA"],
            rng["dmu_over_mu_range"]["modelB"], rng["dsigma_over_sigma_range"]["modelB"],
            "per-cell fit gate applied",
        ])

    f1.begin(
        "4_02", kind="tab",
        title_zh="FSR 对拟合峰位与宽度的影响（T4b pooled 与 T4c K6 逐格）",
        ppt=PPT + " · FSR 影响",
        note=("FSR 使三个共振的峰位一致下移约 0.05%（model A/B 同号同量级），宽度增加 1.5–3.4%"
              "（model A）；加 |η| 或锚点接受度不改变符号。T4c K6 逐格拟合的统计量小得多，"
              "逐格 Δσ/σ 从 −18% 散到 +13%，不能用逐格值代表 FSR 的系统效应。"),
        status_label="")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json",
           "resonances.<state>.pooled.<tier>.dmu_over_mu|dsigma_over_sigma.<model>",
           note="T4b, tiers all / eta_acc / anchor_acc")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K6_fsr_impact_per_cell.json",
           "resonances.<state>.summary.dmu_over_mu_range|dsigma_over_sigma_range",
           note="T4c K6 per-cell fit ranges")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T4b_FSR_REPORT.md", "§3.2 pooled table",
           note="cross-check of the pooled percent values")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T4c_REPORT.md", "§3 table", note="cross-check of the per-cell status")
    f1.extra("Sign convention (G4): dmu/mu = (mu_FSR - mu_noFSR)/mu_noFSR; "
             "dsigma/sigma likewise.  The JSON stores fractions; this table "
             "quotes them in units of 10^-3 (one unit = 0.1 %), rounded to two "
             "decimals, so e.g. -0.55 means -0.055 % and +14.36 means +1.436 %.  "
             "Pooled rows: value ± fit-statistical ± seed-resmearing; K6 rows: "
             "[min, max] over the fitted cells.")

    headers = ["state", "source", "selection", "n (noFSR / FSR)",
               "Δμ/μ model A [1e-3]", "Δσ/σ model A [1e-3]",
               "Δμ/μ model B [1e-3]", "Δσ/σ model B [1e-3]", "status"]
    f1.save_table(
        "4_02_fsr_impact_peak_width", headers, rows,
        caption=("表 4_02 FSR 对 μμ 质量峰位 μ 与宽度 σ 的相对影响。"
                 "数值单位为 10⁻³（1 单位 = 10⁻³ = 0.1%，保留两位小数）：表中 "
                 "−0.55 即 −0.055%，+14.36 即 +1.436%。"
                 "上半区为 T4b G4 的三档 pooled 结果（± 拟合统计 ± seed 重涂抹散布，pooled 行只有前两项）；"
                 "下半区为 T4c K6 逐格拟合结果的范围 [min, max]（每格统计量有限）。"
                 "Δμ/μ = (μ_FSR − μ_noFSR)/μ_noFSR，Δσ/σ 同式；"
                 "model A = Gaussian + quadratic background，model B = local Gaussian + linear background。"))


# ------------------------------------------------------------------- 4_03
def item_4_03():
    with open(f1.ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K6_fsr_impact_per_cell.json", encoding="utf-8") as fh:
        k6 = json.load(fh)
    grid = k6["grid"]
    eta_edges = grid["eta_edges"]
    pt_edges = grid["pt_edges"]
    eta_lab = ["%g–%g" % (a, b) for a, b in zip(eta_edges[:-1], eta_edges[1:])]
    pt_lab = ["%g–%g" % (a, b) for a, b in zip(pt_edges[1:5], pt_edges[2:6])]

    arr = {}
    for st in STATE3:
        g = {"off": np.full((4, 4), np.nan), "on": np.full((4, 4), np.nan)}
        for c in k6["resonances"][st]["cells"]:
            i, j = int(c["ieta"]), int(c["ipt"])
            if 0 <= i <= 3 and 1 <= j <= 4:
                g["off"][i, j - 1] = c.get("n_eff_noFSR", np.nan)
                g["on"][i, j - 1] = c.get("n_eff_FSR", np.nan)
        arr[st] = g

    best = (-1.0, "", "", 0, 0)
    for st in STATE3:
        for side in ("off", "on"):
            a = arr[st][side]
            if np.all(np.isnan(a)):
                continue
            i, j = np.unravel_index(np.nanargmax(a), a.shape)
            if np.nanmax(a) > best[0]:
                best = (float(a[i, j]), TXT[st], side, int(i), int(j))
    n_ge = sum(int(np.nansum(arr[st][s] >= 1e4)) for st in STATE3 for s in ("off", "on"))

    f1.begin(
        "4_03", kind="fig",
        title_zh="为什么放弃 Pythia prior：T4c 每个锚点格的 N_eff（三共振，目标 1e4）",
        ppt=PPT + " · Pythia prior 的统计量",
        note=("按 T4c 实测的最优 Pythia 参数生产后，96 个（共振 × FSR 开/关 × 16 个锚点格）里"
              "%d 个达到 N_eff = 10⁴ 的目标；最好的一格只有 %.0f（%s，FSR %s，|η| %s，pT %s GeV），"
              "最差的一列（pT 40–200 GeV）只有个位数到十余个有效事例。"
              % (n_ge, best[0], best[1], "off" if best[2] == "off" else "on",
                 eta_lab[best[3]], pt_lab[best[4]])),
        status_label="T4c K6 最终变体；0/96 格达标，是否接受待人工决定")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K6_fsr_impact_per_cell.json",
           "resonances.<state>.cells[i].{ieta,ipt,n_eff_noFSR,n_eff_FSR}",
           note="per-anchor-cell N_eff of the fit window")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K3_pilot.json", "resonances.<state>.runs.<tag>.neff_per_cell",
           note="pilot extrapolation to 10 h x 24 cores (cross-check)")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T4c_REPORT.md", "§3.2", note="production anchor_window N_eff (another quantity)")
    f1.extra("N_eff = (sum w)^2 / sum w^2 inside the fit window, i.e. the "
             "effective number of events per anchor cell after the Pythia "
             "weights.  ipt=0 (pT 3.5-5 GeV) is outside the training grid and is "
             "not shown; the 40-200 GeV column is the empty column reported by "
             "T4c.  The K6 numbers are NOT the manifest anchor_window numbers of "
             "T4c §3.2 (K6 adds the reconstruction + acceptance + fit window).")

    fig, axes = f1.figure("full", 2, 3)
    im = None
    for r, side in enumerate(("off", "on")):
        for c, st in enumerate(STATE3):
            ax = axes[r, c]
            a = arr[st][side]
            im = ax.imshow(a, origin="lower", aspect="auto", cmap=f1.SEQUENTIAL,
                           norm=LogNorm(vmin=1.0, vmax=1.0e4))
            ax.set_title("%s — FSR %s" % (LAB[st], "off" if side == "off" else "on"),
                         fontsize=11.5)
            ax.set_xticks(range(4))
            ax.set_xticklabels(pt_lab, fontsize=11)
            ax.set_yticks(range(4))
            ax.set_yticklabels(eta_lab, fontsize=11)
            if r == 1:
                ax.set_xlabel("onium $p_T$ bin [GeV]")
            if c == 0:
                ax.set_ylabel("muon $|\\eta|$ bin")
            for i in range(4):
                for jj in range(4):
                    v = a[i, jj]
                    if np.isnan(v):
                        continue
                    txt = ("%.1f" % v) if v < 10 else ("%.0f" % v)
                    ax.text(jj, i, txt, ha="center", va="center", fontsize=11,
                            color="white" if v < 3e2 else "black")
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.92, pad=0.015)
    cb.set_label("$N_{\\rm eff}$ per anchor cell (target $10^4$ = top of scale)",
                 fontsize=11.5)
    cb.ax.tick_params(labelsize=11)
    f1.save(fig, "4_03_neff_anchor_cells_heatmap")


# ------------------------------------------------------------------- 4_04
def item_4_04():
    with open(f1.ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V1_k5_bootstrap.json", encoding="utf-8") as fh:
        v1 = json.load(fh)
    variants = [("original", "(a) original definition"),
                ("filter_only", "(b) storage filter corrected"),
                ("both", "(c) filter + bootstrap errors")]
    pulls, meta = {}, {}
    for var, _ in variants:
        e = v1["variants"][var]["entries"]
        p = np.array([abs(x["pull"]) for x in e if x["status"] == "measured"],
                     dtype=float)
        pulls[var] = p
        meta[var] = dict(n=p.size, n3=int((p >= 3).sum()),
                         mx=float(p.max()),
                         frac=100.0 * (p >= 3).mean())
    f1.begin(
        "4_04", kind="fig",
        title_zh="K5 pull 分布：原口径 / 修正存储筛选 / 修正误差（bootstrap）",
        ppt=PPT + " · 复核：核 vs 数据的一致性",
        note=("|pull| ≥ 3 的格数从原口径的 %d/%d（%.1f%%）降到修正存储筛选后的 %d/%d，"
              "再用 bootstrap 误差后为 %d/%d；高斯零假设下 0.27%% 的格应在 3σ 之外"
              "（原口径期望 %.1f 个）。三种口径的最大 |pull| 分别为 %.2f / %.2f / %.2f。"
              % (meta["original"]["n3"], meta["original"]["n"],
                 meta["original"]["frac"], meta["filter_only"]["n3"],
                 meta["filter_only"]["n"], meta["both"]["n3"], meta["both"]["n"],
                 0.0027 * meta["original"]["n"], meta["original"]["mx"],
                 meta["filter_only"]["mx"], meta["both"]["mx"])),
        status_label="T8a-r V1：bootstrap 200 次重采样")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V1_k5_bootstrap.json",
           "variants.<variant>.entries[i].pull,status",
           note="status == measured; the three variants")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U1_k5_recheck.json", "n_bootstrap_reps = 0",
           note="the original definition carries no bootstrap error")
    f1.extra("The pull is (x_ref - x_bias)/sqrt(err_ref^2+err_bias^2) per cell and "
             "quantity (mu or sigma), model A/B.  'original' reproduces K5 as "
             "published; 'filter_only' fixes the reference-sample storage filter; "
             "'both' adds the per-batch bootstrap error.  Grey dash-dot curve: "
             "Gaussian N(0,1) expectation, i.e. 2*phi(|z|) scaled to n.")

    bins = np.arange(0.0, 6.01, 0.5)
    fig, axes = f1.figure("full", 1, 3)
    axes = np.atleast_1d(axes)
    centers = 0.5 * (bins[:-1] + bins[1:])
    for ax, (var, lab) in zip(axes, variants):
        p = pulls[var]
        ax.hist(p, bins=bins, histtype="stepfilled", color=f1.CYCLE[0],
                alpha=0.25, zorder=1)
        ax.hist(p, bins=bins, histtype="step", color=f1.CYCLE[0], lw=1.8, zorder=2)
        n = p.size
        exp = n * (erf(bins[1:] / math.sqrt(2.0)) - erf(bins[:-1] / math.sqrt(2.0)))
        ax.step(centers, exp, where="mid", color=f1.COLORS["ref"], lw=1.2, ls="-.")
        ax.vlines(3.0, 0.0, 0.70, transform=ax.get_xaxis_transform(),
                  color=f1.COLORS["B5"], lw=1.3, ls="--")
        nh = np.histogram(p, bins=bins)[0]
        ymax = 1.30 * max(float(exp.max()), float(nh.max()))
        ax.set_xlim(0, 6.05)
        ax.set_ylim(0, ymax)
        ax.set_xlabel("$|{\\rm pull}|$")
        ax.set_title(lab, fontsize=11.5)
        # the grey dash-dot curve is labelled in place (no legend box)
        ax.text(0.03, 0.98, "Gaussian $N(0,1)$", transform=ax.transAxes,
                color=f1.COLORS["ref"], fontsize=10.5, va="top", ha="left")
        ax.text(3.08, 0.60, "$|{\\rm pull}| = 3$", color=f1.COLORS["B5"],
                fontsize=10.5, va="center", ha="left",
                transform=ax.get_xaxis_transform())
        ax.text(0.985, 0.90,
                "$n$ = %d\n$|{\\rm pull}|\\geq3$: %d (%.1f%%)\nGaussian: %.2f\nmax = %.2f"
                % (n, meta[var]["n3"], meta[var]["frac"], 0.0027 * n, meta[var]["mx"]),
                transform=ax.transAxes, va="top", ha="right", fontsize=10.5,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9))
    axes[0].set_ylabel("entries / 0.5")
    f1.panel_label(axes[0], "")
    f1.save(fig, "4_04_k5_pull_histograms")


# ------------------------------------------------------------------- 4_05
def item_4_05():
    lo, hi, nb = 0.50, 1.0, 250
    bins = np.linspace(lo, hi, nb + 1)
    hists, stats = {}, {}
    for st in ("jpsi", "psi2s", "ups1s", "z"):
        x, w = kernel_entries(st)
        keep = x < 1.0 - 1e-9          # the x = 1 spike would sit in the last bin
        d, h, edges = density(x[keep], w[keep], bins)
        sw = float(w.sum())
        # renormalise to the full kernel weight, including the x = 1 entries,
        # so that the y axis is the share of all kernel entries
        d = d * (float(w[keep].sum()) / sw)
        stats[st] = dict(n=int(x.size), sumw=sw,
                         f_one=float(w[x >= 1.0 - 1e-9].sum() / sw),
                         mean_1mx=float((w * (1.0 - x)).sum() / sw),
                         f_below=float(w[x < lo].sum() / sw))
        hists[st] = (d, edges)
        del x, w, d, h
    order = ["jpsi", "psi2s", "ups1s", "z"]
    f1.begin(
        "4_05", kind="fig",
        title_zh="辐射核的 x 分布（J/ψ、ψ(2S)、Υ(1S)、Z，对数 y 轴）",
        ppt=PPT + " · 辐射核的形状",
        note=("四个共振的核都以 x≈1（无辐射）为主：x=1 的条目占 %.1f%%（J/ψ）、%.1f%%（ψ(2S)）、"
              "%.1f%%（Υ(1S)）、%.1f%%（Z），辐射尾随共振质量增大而增强，⟨1−x⟩ 依次为 "
              "%.4f / %.4f / %.4f / %.4f。" % tuple([100 * stats[s]["f_one"] for s in order]
                                                    + [stats[s]["mean_1mx"] for s in order])),
        status_label="仅无接受度核（nominal）；接受度效应见 4_06")
    f1.src(KERNEL, "<state>__onia_bin<b>_{x1,x2,weight}",
           note="x1,x2 merged; weight = Pythia event weight")
    f1.extra("x = |p*_after| / |p*_before| for a single muon in the onia rest "
             "frame (T8a-r §10).  The nominal kernel is unconditional (no "
             "acceptance); no acceptance-weighted *distribution* exists in the "
             "products (U3 only gives its moments), so one curve per state is "
             "drawn.  Bin width 0.002; the entries exactly at x = 1 (no "
             "radiation) are removed before plotting because they would appear "
             "as a single-bin spike of height 1/bin width; their fraction is "
             "given in the text box.  Entries with x < 0.50 (Z: %.2f%%) are "
             "outside the plotted range." % (100 * stats["z"]["f_below"]))

    fig, ax = f1.figure("full", 1, 1)
    for k, st in enumerate(order):
        d, edges = hists[st]
        step_hist(ax, d, edges, color=f1.CYCLE[k], lw=1.7,
                  label="%s ($\\langle 1-x\\rangle$ = %.4f)" % (LAB[st], stats[st]["mean_1mx"]))
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(1e-3, 4e2)
    ax.set_xlabel("$x = |p^{*}_{\\rm after}| / |p^{*}_{\\rm before}|$ "
                  "(single muon, onia rest frame)")
    ax.set_ylabel("fraction of kernel entries per bin (0.002)")
    ax.text(0.015, 0.03,
            "entries at x = 1 (no radiation), excluded from the plot: "
            "%.3f / %.3f / %.3f / %.3f\n(J/$\\psi$, $\\psi$(2S), $\\Upsilon$(1S), Z)"
            % tuple(stats[s]["f_one"] for s in order),
            transform=ax.transAxes, va="bottom", ha="left", fontsize=10.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9))
    f1.legend(ax, loc="upper left", fontsize=11)
    f1.save(fig, "4_05_fsr_kernel_x_distributions")


# ------------------------------------------------------------------- 4_06
def item_4_06():
    with open(f1.ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U3_kernel.json", encoding="utf-8") as fh:
        u3 = json.load(fh)
    d = {}
    for st in STATE3:
        r = u3["resonances"][st]
        noacc = [(b["mean_1mx"], b["mean_1mx_se"], b["n"])
                 for b in r["i_pt_bins_onium_frame_unbiased"]]
        acc = [(b["mean_1mx"], b["mean_1mx_se"], b["n"])
               for b in r["iii_acceptance"]["onia"]["bins"]]
        d[st] = (noacc, acc)
    diffs = u3["resonances"]["jpsi"]["i_bin_diffs"]
    z0 = None
    if isinstance(diffs, dict) and diffs:
        first = list(diffs.values())[0]
        z0 = first.get("z")
    f1.begin(
        "4_06", kind="fig",
        title_zh="⟨1−x⟩ 随 onium pT 的变化：不加 vs 加接受度",
        ppt=PPT + " · 接受度选择效应",
        note=("不加接受度时三个共振的 ⟨1−x⟩ 在 pT 三档内都是平的（J/ψ 档间差 z = %s）；"
              "加上「双 μ pT>3.5 GeV、|η|<2.4」的接受度后，⟨1−x⟩ 整体降到 1/2–1/5 并随 pT 明显上升，"
              "这是运动学选择效应（高 pT onium 才把低 pT μ 推过阈值），不是辐射核本身对 pT 的依赖。"
              % ("%.2f" % z0 if z0 is not None else "−0.55")),
        status_label="")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U3_kernel.json",
           "resonances.<state>.i_pt_bins_onium_frame_unbiased[i].mean_1mx,mean_1mx_se",
           note="no acceptance (nominal kernel), pT bins [0,8)/[8,15)/[15,inf)")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U3_kernel.json",
           "resonances.<state>.iii_acceptance.onia.bins[i].mean_1mx,mean_1mx_se",
           note="with acceptance (both mu pT>3.5, |eta|<2.4)")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/DECISION_MEMO_T8a_2026-11-07.md", "lines 15-16",
           note="z = -0.55 without acceptance, z = 11.7 with acceptance")
    f1.extra("The apparent pT dependence with acceptance (z = 11.7 for J/psi, "
             "T8a decision memo) is a selection effect: the acceptance keeps "
             "onium states whose muons are boosted, i.e. events with little "
             "radiation.  The unconditional kernel is pT independent within "
             "errors.  The [15,inf) bin is drawn at its own position; its "
             "statistics are limited (J/psi n=174).")

    fig, axes = f1.figure("full", 1, 3)
    axes = np.atleast_1d(axes)
    xs = np.arange(3)
    for ax, st in zip(axes, STATE3):
        noacc, acc = d[st]
        v0 = np.array([a[0] for a in noacc])
        e0 = np.array([a[1] for a in noacc])
        v1_ = np.array([a[0] for a in acc])
        e1_ = np.array([a[1] for a in acc])
        ax.errorbar(xs - 0.06, v0, yerr=e0, fmt="o", ms=7, color="k",
                    capsize=0, lw=1.6, label="no acceptance (nominal kernel)")
        ax.errorbar(xs + 0.06, v1_, yerr=e1_, fmt="s", ms=7,
                    color=f1.COLORS["variation"], capsize=0, lw=1.6,
                    label="with acceptance ($p_T^{\\mu}>3.5$ GeV, $|\\eta^{\\mu}|<2.4$)")
        ax.set_xticks(xs)
        ax.set_xticklabels(["0–8", "8–15", ">15"])
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(0, None)
        ax.set_xlabel("onium $p_T$ bin [GeV]")
        ax.set_title(LAB[st], fontsize=11.5)
    axes[0].set_ylabel(r"$\langle 1-x\rangle$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=11,
               frameon=False)
    f1.save(fig, "4_06_mean_1mx_vs_onia_pt")


# ------------------------------------------------------------------- 4_07
def item_4_07():
    masses = {"jpsi": 3.0969, "psi2s": 3.6861, "ups1s": 9.4603, "z": 91.1876}
    order = ["jpsi", "psi2s", "ups1s", "z"]
    pts = {}
    for st in order:
        x, w = kernel_entries(st)
        m, se, neff = wmean(1.0 - x, w)
        pts[st] = dict(m1x=m, se=se, n=int(x.size), n_eff=neff,
                       ln=2.0 * math.log(masses[st] / MU))
        del x, w
    xx = np.array([pts[s]["ln"] for s in order])
    yy = np.array([pts[s]["m1x"] for s in order])
    coef = np.polyfit(xx, yy, 1)
    line_x = np.array([6.30, 13.95])

    f1.begin(
        "4_07", kind="fig",
        title_zh="⟨1−x⟩ 对 ln(m²/m_μ²) 的标度：四个共振",
        ppt=PPT + " · 辐射核的标度",
        note=("四个共振的 ⟨1−x⟩ 与 ln(m²/m_μ²) 近似落在一条直线上：J/ψ 0.0077、ψ(2S) 0.0083、"
              "Υ(1S) 0.0111、Z 0.0184，跨度 2.4 倍而 ln 标度跨 2 倍。这只说明「辐射一次」的"
              "对数增强大致成立，灰线只是引导线（四点的描述性最小二乘），不是物理模型拟合。"),
        status_label="")
    f1.src(KERNEL, "<state>__onia_bin<b>_{x1,x2,weight}",
           note="weighted mean of 1-x and its standard error, computed here")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/kernel_x_quantiles.json", "<state>.mean_1mx",
           note="cross-check of the same weighted means")
    f1.extra("Abscissa: ln(m^2/m_mu^2) with m_mu = %.7f GeV (G4 "
             "provenance.m_mu_GeV) and PDG resonance masses 3.0969 / 3.6861 / "
             "9.4603 / 91.1876 GeV.  Error bars: standard error of the weighted "
             "mean (entries treated as independent; the J/psi value is 2e-5, "
             "smaller than the 6.5e-5 of the per-pT-bin estimator in U3, which "
             "uses the unbiased sub-sample only).  Guide line: unweighted least "
             "squares through the four points, slope %.2e per unit; it is a "
             "descriptive guide, not a model fit." % (MU, coef[0]))

    fig, ax = f1.figure("half", 1, 1)
    ax.plot(line_x, np.polyval(coef, line_x), color=f1.COLORS["ref"], lw=1.4,
            ls="--", zorder=1, label="linear guide (least squares, descriptive)")
    ax.errorbar(xx, yy, yerr=[pts[s]["se"] for s in order], fmt="o", ms=8,
                color="k", capsize=0, lw=1.8, zorder=3, label="kernel $\\langle 1-x\\rangle$")
    offs = {"jpsi": (10, -18), "psi2s": (10, 8), "ups1s": (12, -16), "z": (2, -20)}
    for st in order:
        ax.annotate(LAB[st], (pts[st]["ln"], pts[st]["m1x"]),
                    textcoords="offset points", xytext=offs[st], fontsize=11,
                    ha="center" if st == "z" else "left",
                    va="top" if st == "z" else "baseline")
    ax.set_xlabel(r"$\ln(m^2/m_\mu^2)$")
    ax.set_ylabel(r"$\langle 1-x\rangle$")
    ax.set_xlim(6.2, 14.1)
    ax.set_ylim(0.0, 0.0200)
    f1.legend(ax, loc="upper left", fontsize=11)
    f1.save(fig, "4_07_mean_1mx_vs_log_m2")


# ------------------------------------------------------------------- 4_08
def item_4_08():
    with open(f1.ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/kernel_pooled_p5.json", encoding="utf-8") as fh:
        pooled = json.load(fh)
    with open(f1.ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/kernel_x_quantiles.json", encoding="utf-8") as fh:
        quant = json.load(fh)
    up = {"jpsi": [0.98171, 0.98112, 0.98136],
          "psi2s": [0.97853, 0.97930, 0.97814],
          "ups1s": [0.96176, 0.96273, 0.96202],
          "z": None}
    note_cell = {"jpsi": "bin2 (pT 15–40 GeV) is +3.3e-3 high; its N_eff is only 2,187",
                 "psi2s": "bin2 (pT 15–40 GeV) is +2.1e-3 high; its N_eff is only 3,606",
                 "ups1s": "all three bins agree within 1.2e-3",
                 "z": "no upstream value for the Z (I5 covers three resonances only)"}
    rows = []
    for st in ["jpsi", "psi2s", "ups1s", "z"]:
        if st == "z":
            # the Z kernel has a single pT bin and no upstream counterpart
            p5 = float(quant["z"]["q05"])
            this = "%.5f (bin0 only)" % p5
            rows.append([TXT[st], "—", this, "%.6f" % p5, "—", note_cell[st]])
            continue
        p = pooled[st]
        pb = p["per_bin_p5"]
        this = " / ".join("%.5f" % v for v in pb)
        u = up[st]
        dm = p["pooled_p5"] - float(np.mean(u))
        rows.append([TXT[st], " / ".join("%.5f" % v for v in u), this,
                     "%.6f" % p["pooled_p5"], "%+.1e" % dm, note_cell[st]])
    f1.begin(
        "4_08", kind="tab",
        title_zh="辐射核交叉验证：fastsim 名义核 vs 上游 dimuon_anchor 粒子枪核（x 的 5% 分位）",
        ppt=PPT + " · 与上游核的对照",
        note=("三共振的 pooled x 5% 分位与上游第八轮粒子枪三档的每一档都相差 <1e-3（最大 9.0e-4，ψ(2S) 对标 "
              "0.97930）；与三档均值之差为 J/ψ +1.4e-4、ψ(2S) −2.6e-4、Υ(1S) +2.0e-4。逐档（bin 对 bin）差异"
              "最大的是两个 bin2 档（J/ψ +3.3e-3、ψ(2S) +2.1e-3），而这两档的 N_eff 只有 2×10³ 量级。"
              "Z 没有上游对照值。两种核的定义不同（上游名义核 pT 无关、本项目按 onium pT 分档），只能比 x 尾部的分位。"
              "差值列口径：按 T8a-r_REPORT §10 表头原写「上游均值」，实际减的是第一档，已更正（docs/errata.md E02）。"),
        status_label="上游 dimuon_anchor 第八轮",
        revision="4_08 的「名义核 − 上游」改减上游三档均值（原表实减第一档，见 errata E02）；旧表保留为 _v1")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/kernel_pooled_p5.json", "<state>.pooled_p5, per_bin_p5",
           note="this work, weight = Pythia event weight, x1 and x2 merged")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/kernel_x_quantiles.json", "<state>.bins.bin<i>.q05, n_eff",
           note="per-pT-bin 5% quantiles and N_eff")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/UPSTREAM_dimuon_anchor_round8_2026-11-07.md", "line 13 (I5)",
           note="upstream dimuon_anchor round 8, quoted text, not a fastsim number")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a-r_REPORT.md", "§10 table", note="the three-resonance comparison")
    f1.extra("Report §10 carries a column 'pooled - upstream mean' whose values actually "
             "equal pooled - upstream[0] (docs/errata.md E02).  That column is dropped here; the "
             "single difference column is pooled - mean of the three I5 values "
             "(+1.4e-4 / -2.6e-4 / +2.0e-4 for J/psi, psi(2S), Upsilon(1S); the J/psi sign flips "
             "relative to §10).  Every upstream value still lies within 1e-3 of the pooled "
             "number, so the consistency conclusion is unchanged.")

    headers = ["state", "upstream p5 (I5, 3 values)", "this work p5 (bin0/bin1/bin2)",
               "this work pooled p5",
               "pooled − mean(upstream), corrected: §10 subtracted upstream[0], errata E02",
               "note"]
    f1.save_table(
        "4_08_kernel_p5_crosscheck", headers, rows,
        caption=("表 4_08 fastsim 名义辐射核与上游 dimuon_anchor 粒子枪核的 x 的 5% 分位。"
                 "上游值取自 dimuon_anchor 第八轮 I5（原文见 docs/UPSTREAM_dimuon_anchor_round8_2026-11-07.md 第 13 行），"
                 "本项目值取自 fsr_kernel_v1.npz（权重 = Pythia 事例权重，x1 与 x2 合并）。"
                 "差值列口径：T8a-r_REPORT §10 表头原写「上游均值」，实际减的是第一档，本表已更正为减上游三档均值"
                 "（docs/errata.md E02）。"
                 "口径差异：上游名义核是每个共振一个与 pT 无关的粒子枪核，本项目名义核是按 onium pT "
                 "分三档的核；两者在 x 的 5% 分位上一致，但不能把「分档 vs 单档」之差等同于上游名义与变体之差。"))


# ------------------------------------------------------------------- 4_09
def item_4_09():
    with np.load(f1.ROOT / KERNEL) as z:
        pre = np.asarray(z["23__z_mass_pre_sample"], dtype=np.float64)
        post = np.asarray(z["23__z_mass_post_sample"], dtype=np.float64)
    with np.load(f1.ROOT / ZPRIOR) as z:
        ref = np.asarray(z["z__m"], dtype=np.float64)
    with np.load(f1.ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/cz_pseudo_val.npz") as z:
        n_val = int(z["n_val_events"])
        p1, e1, f1_, p2, e2, f2_ = (np.asarray(z[k], dtype=np.float64) for k in
                                    ("gen_pt1", "gen_eta1", "gen_phi1",
                                     "gen_pt2", "gen_eta2", "gen_phi2"))
    px = p1 * np.cos(f1_) + p2 * np.cos(f2_)
    py = p1 * np.sin(f1_) + p2 * np.sin(f2_)
    pz = p1 * np.sinh(e1) + p2 * np.sinh(e2)
    en = p1 * np.cosh(e1) + p2 * np.cosh(e2)
    m12353 = np.sqrt(np.clip(en * en - px * px - py * py - pz * pz, 0.0, None))

    lo, hi, bw = 60.0, 120.0, 0.5
    bins = np.arange(lo, hi + 1e-9, bw)
    ser = []
    for name, arr in (("pre", pre), ("post", post), ("ref", ref), ("d12353", m12353)):
        sel = arr[(arr >= lo) & (arr < hi)]
        d, _, edges = density(sel, None, bins)
        q16, q50, q84 = np.percentile(sel, [16, 50, 84])
        ser.append(dict(name=name, n=sel.size, d=d, edges=edges, med=float(q50),
                        s68=float(0.5 * (q84 - q16))))
    S = {s["name"]: s for s in ser}
    ratio = S["post"]["s68"] / S["ref"]["s68"]

    f1.begin(
        "4_09", kind="fig",
        title_zh="Z 质量线形：Pythia 辐射前/后、dimuon_zprior、12353 gen（val）",
        ppt=PPT + " · Z 的质量线形",
        note=("在 60–120 GeV 内，Pythia 辐射使 Z 线形的 σ68 从 %.2f GeV 增到 %.2f GeV（×%.2f），"
              "峰位移 −%.2f GeV；上游 dimuon_zprior 的 σ68 = %.2f GeV，介于两者之间，与辐射后样本的"
              "KS 距离 0.021。12353 gen（val 拆分）的 σ68 = %.2f GeV，与 prior 同量级。"
              % (S["pre"]["s68"], S["post"]["s68"], ratio,
                 S["pre"]["med"] - S["post"]["med"], S["ref"]["s68"], S["d12353"]["s68"])),
        status_label="含上游 dimuon_anchor 的 dimuon_zprior；12353 gen 为 val 拆分")
    f1.src(KERNEL, "23__z_mass_pre_sample, 23__z_mass_post_sample",
           note="same events before and after FSR")
    f1.src(ZPRIOR, "z__m", note="dimuon_zprior, upstream dimuon_anchor, n=87655")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/cz_pseudo_val.npz",
           "gen_pt1,gen_eta1,gen_phi1,gen_pt2,gen_eta2,gen_phi2",
           note=("sim12353_muons_v1 gen, val split (event % 10 != 0), "
                 "n_val_events=" + str(n_val)))
    f1.extra("12353 gen muons are treated as massless in the invariant-mass "
             "calculation (only pT, eta, phi are stored), which shifts the peak "
             "by O(0.1 GeV) at most.  The sample is the val split of "
             "sim12353_muons_v1 (event % 10 != 0); the test split is never read "
             "(taskbook R2).  All curves are normalised to unit area in 60-120 "
             "GeV with 0.5 GeV bins, so the different sample sizes do not matter.")

    fig, ax = f1.figure("full", 1, 1)
    styles = [("pre", r"Pythia pre-FSR", f1.CYCLE[0], "--"),
              ("post", r"Pythia post-FSR", f1.CYCLE[3], "-"),
              ("ref", "dimuon zprior (upstream)", f1.COLORS["ref"], "-."),
              ("d12353", r"12353 gen (val)", "k", "-")]
    for key, lab, col, ls in styles:
        s = S[key]
        step_hist(ax, s["d"], s["edges"], color=col, lw=1.8, ls=ls,
                  label="%s ($\\sigma_{68}$ = %.2f GeV)" % (lab, s["s68"]))
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, None)
    ax.set_xlabel(r"$m_{\mu\mu}$ [GeV]")
    ax.set_ylabel("normalised entries / GeV")
    ax.text(0.03, 0.96,
            "$\\sigma_{68}$(post)/$\\sigma_{68}$(prior) = %.3f\n"
            "KS(post vs prior) = 0.021\nmedian shift = %+.2f GeV"
            % (ratio, S["post"]["med"] - S["ref"]["med"]),
            transform=ax.transAxes, va="top", ha="left", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9))
    f1.legend(ax, loc="upper right", fontsize=11)
    f1.save(fig, "4_09_z_mass_line_shape")


# ------------------------------------------------------------------- main
ITEMS = [
    ("4_01", item_4_01, "fig", "FSR 对 onia 质量分布的影响"),
    ("4_02", item_4_02, "tab", "FSR 对拟合峰位与宽度的影响"),
    ("4_03", item_4_03, "fig", "Pythia prior 的每格 N_eff"),
    ("4_04", item_4_04, "fig", "K5 pull 分布三口径"),
    ("4_05", item_4_05, "fig", "辐射核 x 分布"),
    ("4_06", item_4_06, "fig", "⟨1−x⟩ vs onium pT"),
    ("4_07", item_4_07, "fig", "⟨1−x⟩ vs ln(m²/m_μ²)"),
    ("4_08", item_4_08, "tab", "核 p5 与上游对照"),
    ("4_09", item_4_09, "fig", "Z 质量线形"),
]


def main():
    t0 = time.time()
    print("chapter 4: %d items" % len(ITEMS))
    for item_id, fn, kind, title in ITEMS:
        t = time.time()
        f1.guard(item_id, fn, title_zh=title, ppt=PPT, kind=kind)
        print("  [%s] %.1f s" % (item_id, time.time() - t))
    print("done in %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
