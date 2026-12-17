#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Chapter 2 (data) items 2_01-2_08 for the FIG1 progress pack.

All inputs are read-only project artifacts (verify/*.json, work/anchors/*.npz and the
already-derived npz datasets).  No network is trained, evaluated or sampled; the only
computation is re-binning existing arrays / taking medians, as allowed by the task book.

Run (PowerShell, from the workspace root):
    $env:PYTHONIOENCODING="utf-8"; $env:MPLBACKEND="Agg"
    & repo\.venv\Scripts\python.exe code\fig1_ch2.py
"""
from __future__ import annotations

import glob
import math

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

import fig1_common as f1

f1.limit_threads(2)

PPT = "第2章 数据"

DS_12353 = "D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1"
DS_TTBAR = "D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_full_v1/12354_TTbar"

# upstream (read-only) pair-level dataset of the dimuon_anchor side
UPSTREAM_PAIRS = ("D:/otus_program_data/dimuon_anchor/datasets/"
                  "dimuon_pairs_v1")

CAL_LABEL = {"A": "A", "B": "B", "Aprime": r"A$^{\prime}$", "Bprime": r"B$^{\prime}$"}
CAL_NICE = {"A": "A (all rows)", "B": "B ($|d_{xy}|<0.05$ cm)",
            "Aprime": r"A$^{\prime}$ ($\Delta R<0.01$)",
            "Bprime": r"B$^{\prime}$ ($\Delta R<0.01$ and $|d_{xy}|<0.05$ cm)"}

# local palette for caliber / charge-coding (baseline colours stay reserved for ch.3+)
C_CAL = {"A": "#c6c6c6", "Aprime": "#7a7a7a", "B": "#9ecae1", "Bprime": "#2171b5"}
C_MC = f1.COLORS["sim"]
C_TAIL = f1.COLORS["B5"]

_CACHE: dict = {}


# ---------------------------------------------------------------- small helpers
def _centers(edges):
    return 0.5 * (np.asarray(edges[:-1], float) + np.asarray(edges[1:], float))


def _med_ci(v):
    """Median with a distribution-free (order-statistic) 95% CI."""
    v = np.sort(np.asarray(v, dtype=float))
    n = v.size
    if n == 0:
        return np.nan, np.nan, np.nan
    k = n // 2
    med = float(v[k]) if n % 2 else 0.5 * (float(v[k - 1]) + float(v[k]))
    half = 0.5 * 1.959963984540054 * math.sqrt(n)
    lo = float(v[max(int(math.floor(n / 2.0 - half)), 0)])
    hi = float(v[min(int(math.ceil(n / 2.0 + half)), n - 1)])
    return med, lo, hi


def _phi_axis(ax):
    ticks = [-np.pi, -np.pi / 2.0, 0.0, np.pi / 2.0, np.pi]
    ax.set_xticks(ticks)
    ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    ax.set_xlim(-np.pi, np.pi)


# ---------------------------------------------------------------- heavy loaders
def load_ttbar_dphi():
    """dphi distributions for 12354 TTbar within caliber B, split by dR (in memory only)."""
    if "ttbar" in _CACHE:
        return _CACHE["ttbar"]
    lo, hi, nb = -0.06, 0.06, 600
    h_core = np.zeros(nb)
    h_tail = np.zeros(nb)
    nB = n_core = n_tail = 0
    n_abs_gt = 0
    for p in sorted(glob.glob(str(f1.ROOT / DS_TTBAR / "part-*.npz"))):
        with np.load(p) as z:
            rphi = z["reco_phi"]
            gphi = z["gen_phi"]
            dR = z["dR"]
            pass_dxy = z["pass_dxy"]
        sel = pass_dxy == 1
        dphi = np.arctan2(np.sin(rphi[sel] - gphi[sel]), np.cos(rphi[sel] - gphi[sel]))
        r = dR[sel]
        core = r < 0.01
        nB += dphi.size
        n_core += int(core.sum())
        n_tail += int((~core).sum())
        n_abs_gt += int((np.abs(dphi) > 0.01).sum())
        h_core += np.histogram(dphi[core], bins=nb, range=(lo, hi))[0]
        h_tail += np.histogram(dphi[~core], bins=nb, range=(lo, hi))[0]
    edges = np.linspace(lo, hi, nb + 1)
    out = dict(edges=edges, h_core=h_core, h_tail=h_tail, nB=nB, n_core=n_core,
               n_tail=n_tail, n_abs_gt=n_abs_gt)
    _CACHE["ttbar"] = out
    return out


def load_rk_phi():
    """Median r_k per (|eta|, phi, charge) cell from 12353 restricted to train+val (R2)."""
    if "rkphi" in _CACHE:
        return _CACHE["rkphi"]
    edges_phi = np.linspace(-np.pi, np.pi, 13)
    eta_edges = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
    acc = {(c, i): [] for c in (1, -1) for i in range(4)}
    n_rows = 0
    n_used = 0
    for p in sorted(glob.glob(str(f1.ROOT / DS_12353 / "part-*.npz"))):
        with np.load(p) as z:
            sp = z["split"]
            gp = z["gen_pt"]
            rp = z["reco_pt"]
            ge = z["gen_eta"]
            gphi = z["gen_phi"]
            q = z["reco_charge"]
        n_rows += sp.size
        m = (sp != 2) & (gp >= 15.0) & (gp < 40.0) & (np.abs(ge) < 2.4) & (rp > 0)
        n_used += int(m.sum())
        ie = np.digitize(np.abs(ge[m]), eta_edges) - 1
        ip = np.clip(np.digitize(gphi[m], edges_phi) - 1, 0, 11)
        rk = (gp[m] / rp[m] - 1.0).astype(np.float32)
        ch = np.sign(q[m]).astype(np.int8)
        keep = (ie >= 0) & (ie < 4) & (ch != 0)
        ie, ip, rk, ch = ie[keep], ip[keep], rk[keep], ch[keep]
        for c in (1, -1):
            for i in range(4):
                s = (ch == c) & (ie == i)
                if s.any():
                    acc[(c, i)].append((ip[s], rk[s]))
    grid = {}
    for c in (1, -1):
        for i in range(4):
            if not acc[(c, i)]:
                continue
            ip = np.concatenate([a[0] for a in acc[(c, i)]])
            rk = np.concatenate([a[1] for a in acc[(c, i)]])
            med = np.full(12, np.nan)
            lo = np.full(12, np.nan)
            hi = np.full(12, np.nan)
            n = np.zeros(12, int)
            for b in range(12):
                v = rk[ip == b]
                n[b] = v.size
                if v.size > 5:
                    med[b], lo[b], hi[b] = _med_ci(v)
            grid[(c, i)] = dict(n=n, med=med, lo=lo, hi=hi)
    out = dict(grid=grid, edges_phi=edges_phi, eta_edges=eta_edges,
               n_rows=n_rows, n_used=n_used)
    _CACHE["rkphi"] = out
    return out


# ================================================================ 2_01 table
def item_2_01():
    f1.begin(
        "2_01", kind="tab",
        title_zh="数据集与口径行数总览：12353 四口径 × train/val/test，四个跨过程样本",
        ppt=PPT,
        note=("口径 A/B/A′/B′ 的行数取自 T7b S1；B′（ΔR<0.01 且 |dxy|<0.05 cm）是 T7b 的默认口径。"
              "12353 的 split 由 event%10 定义；跨过程样本不分 split。test 列只登记行数，"
              "本进度包不含任何 test 集的残差或统计量（任务书 R2）。"),
        status_label="T7b S1 口径（2026-11-07）",
    )
    s1 = f1.load_json("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S1_caliber_effect.json", "n_rows_12353 / n_rows_crossproc")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T7b_STAGE1_REPORT.md", "§1.2 各集行数（两张表）", "与 S1 JSON 逐项一致")
    f1.extra("口径定义见 S1 → effect_val.definition：A=全部行；B=pass_dxy==1；"
             "A′=dR<0.01；B′=dR<0.01 且 pass_dxy==1。")

    rows = []
    cal = ["A", "B", "Aprime", "Bprime"]
    r53 = s1["n_rows_12353"]
    for split, role in [("train", "训练"), ("val", "验证"), ("test", "测试（只登记行数）"),
                        ("total", "合计")]:
        rows.append(["12353 DYJetsToLL (sim12353_muons_v1)", split, role] +
                    [int(r53[c][split]) for c in cal])
    cp = s1["n_rows_crossproc"]
    cp_role = {"12354": "TTbar", "12355": "W1JetsToLNu", "12356": "W2JetsToLNu",
               "12357": "W3JetsToLNu"}
    for key in sorted(cp):
        d = cp[key]
        rows.append([key + " " + cp_role.get(key, ""), "all rows",
                     "跨过程（不分 split）"] + [int(d[c]) for c in cal])

    headers = ["数据集", "子集", "角色", "N (A)", "N (B)", "N (A′)", "N (B′)"]
    f1.save_table("2_01_dataset_overview", headers, rows,
                  caption="表 2_01 数据集与口径行数（来源：verify/T7b/S1_caliber_effect.json → "
                          "n_rows_12353、n_rows_crossproc）。口径：A=全部行；B=pass_dxy（|dxy|<0.05 cm）；"
                          "A′=ΔR<0.01；B′=ΔR<0.01 且 pass_dxy。")


# ================================================================ 2_02 data mass spectrum

# PDG masses marked on the mass spectra (GeV): (mass, label, level, label x).
# level 0 hangs the label from the panel top, level 1 puts it one text line lower,
# so that the low-mass labels and the Upsilon cluster never overlap.
MASS_MARKS = [
    (3.0969, r"J/$\psi$", 0, None),
    (3.6861, r"$\psi$(2S)", 1, None),
    (9.4603, r"$\Upsilon$(1S,2S,3S)", 0, 9.90),
    (10.0233, None, 0, None),
    (10.3552, None, 0, None),
    (91.1876, r"$Z$", 0, None),
]


def load_data_mass():
    """Continuous dimuon-mass histograms of the read-only upstream pair dataset.

    Only the pair-level m column (GeV) is read; the upstream selection
    (nMuon>=2, both muons pT>3.5 GeV, |eta|<=2.4, opposite sign; see manifest.json)
    is already applied, so this is a pure re-binning of the 19 shards.
    """
    if "dmass" in _CACHE:
        return _CACHE["dmass"]
    import time
    t0 = time.time()
    e_lo = np.linspace(2.5, 12.0, 1901)        # 5 MeV bins
    e_hi = np.linspace(60.0, 120.0, 241)       # 250 MeV bins
    e_log = np.geomspace(2.0, 150.0, 301)      # 1.45% wide bins, full panorama
    h_lo = np.zeros(e_lo.size - 1)
    h_hi = np.zeros(e_hi.size - 1)
    h_log = np.zeros(e_log.size - 1)
    files = sorted(glob.glob(UPSTREAM_PAIRS + "/part-*.npz"))
    n_pairs = 0
    for path in files:
        with np.load(path) as z:
            m = z["m"]
        n_pairs += int(m.size)
        h_lo += np.histogram(m, bins=e_lo)[0]
        h_hi += np.histogram(m, bins=e_hi)[0]
        h_log += np.histogram(m, bins=e_log)[0]
    out = dict(e_lo=e_lo, h_lo=h_lo, e_hi=e_hi, h_hi=h_hi, e_log=e_log,
               h_log=h_log, n_pairs=n_pairs, n_shards=len(files),
               wall_s=time.time() - t0)
    _CACHE["dmass"] = out
    return out


def _mass_markers(ax, xlim):
    """Vertical PDG-mass markers with collision-free labels above the data."""
    for mass, lab, lev, lx in MASS_MARKS:
        if not (xlim[0] < mass < xlim[1]):
            continue
        ax.axvline(mass, color="#9a9a9a", lw=0.9, ls=(0, (4, 3)), zorder=1)
        if lab:
            ax.text(mass if lx is None else lx, 0.99 if lev == 0 else 0.90,
                    lab, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=11, color="#333333",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85,
                              pad=1.0))


def item_2_02():
    f1.begin(
        "2_02", kind="fig",
        title_zh="数据双 μ 不变质量连续谱（2.5–12 GeV 与 60–120 GeV；上排线性、下排对数）",
        ppt=PPT,
        note=("连续谱：直接对上游 dimuon_anchor 的 dimuon_pairs_v1（2012 双 μ 对，74,624,201 对）"
              "的 m(μμ) 重分箱，低质量区 2.5–12 GeV 用 5 MeV bin、Z 区 60–120 GeV 用 250 MeV bin，"
              "上排线性、下排对数坐标（空 bin 不画）。竖虚线为 PDG 质量：J/ψ 3.0969、ψ(2S) 3.6861、"
              "Υ(1S,2S,3S) 9.4603/10.0233/10.3552、Z 91.1876 GeV。"),
        status_label="上游 dimuon_anchor 数据（dimuon_pairs_v1，74,624,201 对）",
        revision="补连续质量谱：直接用 dimuon_pairs_v1 的 7,462 万对（任务书第 1 条）；旧的分段窗图保留为 _v1",
    )
    f1.src(UPSTREAM_PAIRS + "/part-*.npz", "m（对级不变质量，GeV；19 个 shard 全部读取）",
           "仅读 m 列做直方图，不重新选事例")
    f1.src(UPSTREAM_PAIRS + "/manifest.json", "selection / n_pairs / n_shards",
           "上游已切好 nMuon>=2、双 μ pT>3.5 GeV、|η|<=2.4、异号")
    d = load_data_mass()
    f1.extra("共读入 %d 个 shard、%s 对；纯重分箱，不产生新的事例选择。"
             % (d["n_shards"], format(d["n_pairs"], ",")))

    fig, axes = f1.figure("full", 2, 2)
    panels = [
        (axes[0][0], d["e_lo"], d["h_lo"], (2.5, 12.0), "Pairs / 5 MeV", False,
         "(a) 2.5–12 GeV, linear y"),
        (axes[0][1], d["e_lo"], d["h_lo"], (2.5, 12.0), "Pairs / 5 MeV", True,
         "(b) 2.5–12 GeV, log y"),
        (axes[1][0], d["e_hi"], d["h_hi"], (60.0, 120.0), "Pairs / 250 MeV", False,
         "(c) 60–120 GeV, linear y"),
        (axes[1][1], d["e_hi"], d["h_hi"], (60.0, 120.0), "Pairs / 250 MeV", True,
         "(d) 60–120 GeV, log y"),
    ]
    for ax, edges, counts, xlim, ylab, logy, title in panels:
        x = _centers(edges)
        y = counts.copy()
        if logy:
            y = np.where(y > 0, y, np.nan)
        ax.step(x, y, where="mid", color="k", lw=1.0)
        ax.set_xlim(*xlim)
        ax.set_xlabel(r"$m_{\mu\mu}$ [GeV]")
        ax.set_ylabel(ylab)
        if logy:
            ax.set_yscale("log")
            ax.set_ylim(0.7, float(np.nanmax(counts)) * 6.0)
        else:
            ax.set_ylim(0.0, float(np.nanmax(counts)) * 1.30)
        _mass_markers(ax, xlim)
        ax.set_title(title, fontsize=12)
    f1.save(fig, "2_02_data_dimuon_mass_lin_log")


# ================================================================ 2_03 caliber effects
def item_2_03():
    f1.begin(
        "2_03", kind="fig",
        title_zh="口径效应：ΔR 匹配与 |dxy| 切选对行数、尾部比例 f3/f5 与剔除选择性的影响（12353 val）",
        ppt=PPT,
        note=("B→B′ 只去掉 1,401,582 行中的 1,233 行（0.088%），但被剔除的行强烈集中于真值尾部："
              "3σ 尾剔除 1.55%、5σ 尾剔除 3.55%，被剔行中 37.3% 落在 3σ 尾内。"
              "因此 B′ 下所有 f3/f5 都下降（最大 −10.4%，d_η 的 f5），σ68 变化在 10⁻⁵ 量级。"),
        status_label="T7b S1（2026-11-07）",
    )
    s1 = f1.load_json("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S1_caliber_effect.json",
                      "effect_val.global / effect_val.tails / n_rows_12353.val")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T7b_STAGE1_REPORT.md", "§1.3 B→B′ 的影响", "与 S1 数字一致")
    ev = s1["effect_val"]
    val = s1["n_rows_12353"]

    fig, axes = f1.figure("full", 1, 3)

    # ---- (a) row counts per caliber, zero-based as deviation from caliber A
    ax = axes[0]
    cals = ["A", "B", "Aprime", "Bprime"]
    vals = [val[c]["val"] for c in cals]
    dev = [100.0 * (v / vals[0] - 1.0) for v in vals]
    ax.bar(range(4), dev, color=[C_CAL[c] for c in cals], width=0.62,
           edgecolor="k", linewidth=0.6)
    ax.axhline(0.0, color="k", lw=0.9)
    for i, (d_, v) in enumerate(zip(dev, vals)):
        if i == 0:
            continue  # A is the reference; its count is in the annotation below
        ax.text(i, d_ - 0.22, "%.4f M" % (v / 1e6), ha="center", va="top", fontsize=11)
    ax.set_xticks(range(4))
    ax.set_xticklabels([CAL_LABEL[c] for c in cals])
    ax.set_xlabel("Caliber")
    ax.set_ylabel("Rows relative to caliber A [%]")
    ax.set_ylim(-3.85, 1.02)
    ax.text(-0.42, 0.82, "N(A) = %s rows" % format(int(vals[0]), ","),
            fontsize=10.5, va="center", ha="left")
    ax.text(-0.42, 0.44, "B$\\rightarrow$B$^{\\prime}$: $-1{,}233$ rows ($-0.088\\%$)",
            fontsize=10.5, va="center", ha="left")
    ax.set_title("(a) Rows per caliber", fontsize=12)

    # ---- (b) f3 / f5 per component, B vs B'
    ax = axes[1]
    comps = [("r_k", r"$r_k$"), ("d_eta", r"$\Delta\eta$"), ("d_phi", r"$\Delta\phi$")]
    xs = []
    labels = []
    x = 0.0
    for cname, clab in comps:
        for tail, tlab in (("f3", "f3"), ("f5", "f5")):
            g = ev["global"][cname]
            b = g["B"][tail]
            bp = g["Bprime"][tail]
            ax.bar(x - 0.19, b, width=0.36, color=C_CAL["B"], edgecolor="k", linewidth=0.6)
            ax.bar(x + 0.19, bp, width=0.36, color=C_CAL["Bprime"], edgecolor="k", linewidth=0.6)
            ax.text(x, max(b, bp) * 1.02, clab, ha="center", va="bottom", fontsize=10.5)
            xs.append(x)
            labels.append(clab + " " + tlab)
            x += 1.0
        x += 0.35
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Tail fraction")
    ax.set_xlabel("Component and tail definition")
    ax.set_ylim(0.0, max(ev["global"]["r_k"]["B"]["f3"], ev["global"]["d_phi"]["B"]["f3"]) * 1.30)
    hB = plt.Rectangle((0, 0), 1, 1, fc=C_CAL["B"], ec="k", lw=0.6)
    hBP = plt.Rectangle((0, 0), 1, 1, fc=C_CAL["Bprime"], ec="k", lw=0.6)
    f1.legend(ax, [hB, hBP], ["B (before)", r"B$^{\prime}$ (default)"], loc="upper left",
              ncol=2, handlelength=1.2)
    ax.set_title("(b) Bulk tail fractions, B vs B$^{\\prime}$", fontsize=12)

    # ---- (c) removal selectivity
    ax = axes[2]
    t = ev["tails"]
    rem = [ev["removed_fraction_of_B"], t["tail3_removed_fraction"], t["tail5_removed_fraction"]]
    labs = ["all rows", "3$\\sigma$ tail", "5$\\sigma$ tail"]
    ax.bar(range(3), [r * 100.0 for r in rem], color=["#cccccc", "#f4a582", "#d6604d"],
           edgecolor="k", linewidth=0.6, width=0.62)
    ax.set_yscale("log")
    for i, r in enumerate(rem):
        ax.text(i, r * 100.0 * 1.12, "%.3f %%" % (r * 100.0), ha="center", va="bottom",
                fontsize=11)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labs)
    ax.set_ylabel("Removed fraction [%]")
    ax.set_xlabel("Region of the B-caliber\nval sample")
    ax.set_ylim(0.04, 40.0)
    ax.text(0.03, 0.96,
            "%.1f%% of removed rows\nsit in the 3$\\sigma$ tail" %
            (100.0 * t["removed_fraction_in_tail3_of_removed"]),
            transform=ax.transAxes, fontsize=11, va="top", ha="left")
    ax.set_title("(c) Removed rows by region", fontsize=12)

    f1.save(fig, "2_03_caliber_effects")


# ================================================================ 2_04 ttbar dphi tail
def item_2_04():
    f1.begin(
        "2_04", kind="fig",
        title_zh="TTbar 中 Δφ 长尾的来源：ΔR<0.01 与 ΔR≥0.01 两组（12354，口径 B）",
        ppt=PPT,
        note=("Δφ = wrap(reco φ − gen φ)。数值由 12354 派生集逐行重算（口径 B，N=2,822,166），"
              "ΔR<0.01 一组完全不产生 |Δφ|>0.01 的尾部，(b) 给出每个 ΔR 区间内的尾比例；"
              "整体尾比例 0.6877% 与 T7a J6 的 27,199 行（0.964% 的 ΔR≥0.01 子集）一致。"),
        status_label="T7a J6 结果（数值与 JSON 交叉核对）",
    )
    j6 = f1.load_json("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi.json",
                      "section_5_dR_composition.by_dR.B.ttbar / tail_composition.ttbar_B / for_j10")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi_measurements.json", "overall / group_comparison", "交叉核对")
    f1.src(DS_TTBAR + "/part-0000.npz", "reco_phi, gen_phi, dR, pass_dxy", "逐行重算 Δφ")
    f1.src(DS_TTBAR + "/part-0001.npz", "reco_phi, gen_phi, dR, pass_dxy", "逐行重算 Δφ")
    f1.extra("口径 B = pass_dxy==1；ΔR 为派生列 hypot(Δη, Δφ)。为保证可复现，箱宽 2×10⁻⁴ rad。")

    d = load_ttbar_dphi()
    w = d["edges"][1] - d["edges"][0]
    x = _centers(d["edges"])
    p_core = d["h_core"] / (d["n_core"] * w)
    p_tail = d["h_tail"] / (d["n_tail"] * w)

    fig, axes = f1.figure("full", 1, 2, gridspec_kw={"width_ratios": [1.35, 1.0]})

    ax = axes[0]
    m1 = p_core > 0
    m2 = p_tail > 0
    ax.step(x[m1], p_core[m1], where="mid", color="k", lw=1.2,
            label=r"$\Delta R<0.01$  (N = %s)" % format(d["n_core"], ","))
    ax.step(x[m2], p_tail[m2], where="mid", color=C_TAIL, lw=1.2,
            label=r"$\Delta R\geq0.01$  (N = %s)" % format(d["n_tail"], ","))
    for s in (-0.01, 0.01):
        ax.axvline(s, color="#7f7f7f", lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set_yscale("log")
    ax.set_ylim(1e-1, 1e5)
    ax.set_xlim(-0.06, 0.06)
    ax.set_xlabel(r"$\Delta\phi = \phi_{\mathrm{reco}}-\phi_{\mathrm{gen}}$ [rad]")
    ax.set_ylabel(r"Probability / $2\times10^{-4}$ rad")
    f1.legend(ax, loc="upper left")
    ax.text(0.985, 0.04, r"vertical lines: $|\Delta\phi| = 0.01$", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=11, color="#555555")
    ax.set_title(r"(a) $\Delta\phi$ in the two $\Delta R$ groups (12354 TTbar, caliber B)",
                 fontsize=12)

    ax = axes[1]
    by = [b for b in j6["section_5_dR_composition"]["by_dR"]["B"]["ttbar"] if b["n"] > 0]
    labels = ["%s" % b["label"] for b in by]
    frac = [100.0 * b["dphi"]["frac_abs_gt_0p01"] for b in by]
    ns = [b["n"] for b in by]
    cols = ["#d9d9d9"] * 3 + ["#f4a582", "#b2182b"]
    ax.bar(range(len(by)), frac, color=cols[:len(by)], edgecolor="k", linewidth=0.6, width=0.65)
    for i, f_ in enumerate(frac):
        ax.text(i, max(f_, 0) + 2.0, "%.1f%%" % f_, ha="center", va="bottom", fontsize=11)
    ax.set_xticks(range(len(by)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylim(0.0, 105.0)
    ax.set_xlabel(r"$\Delta R$ bin (caliber B)")
    ax.set_ylabel(r"Fraction with $|\Delta\phi|>0.01$ [%]")
    ax.set_title(r"(b) Tail fraction per $\Delta R$ bin", fontsize=12)
    ax.text(0.03, 0.80, "100% of the tail sits\nat $\\Delta R\\geq0.01$",
            transform=ax.transAxes, fontsize=11, va="top", ha="left")

    f1.save(fig, "2_04_ttbar_dphi_tail")


# ================================================================ 2_05 r_k vs phi
def item_2_05():
    f1.begin(
        "2_05", kind="fig",
        title_zh="曲率残差 r_k 的中位数随 μ φ 的调制：两电荷反号，按 |η| 分组（12353 train+val）",
        ppt=PPT,
        note=("r_k = pT_gen/pT_reco − 1，按 gen φ 分 12 箱、按 |η| 分 4 组、按 reco 电荷分开；"
              "两电荷的中位数曲线相位相反、量级相近，|η| 越大调制越强。"
              "为遵守任务书 R2，只用派生集的 train+val（12,974,881 行），不含 test。"
              "与 T3 V3（全部 12353 匹配 μ、不要求 ΔR<0.1、含 test）比较：各 |η| 组中位数整体偏低 "
              "0.7–2.4×10⁻³（前向更大，来自派生集的 ΔR<0.1 匹配要求），扣掉该常数后 12 个 φ 箱逐箱差 "
              "≤2.1×10⁻⁴，一阶谐振幅相差 1–3%。"),
        status_label="重算自派生集（train+val），非 V3 全样本",
    )
    f1.src(DS_12353 + "/part-0000..0007.npz",
           "split, gen_pt, reco_pt, gen_eta, gen_phi, reco_charge",
           "逐行重算 r_k（只保留 split != test）")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/V3_charge_phi.json", "phi_structure.rows[*].plus/minus.med",
           "交叉核对（V3 用全部 12353 行，含 test，故不直接引用其数值）")
    f1.extra("选择：gen pT ∈ [15,40) GeV、|gen η| < 2.4、gen 匹配行（派生集已保证 ΔR<0.1）；"
             "φ 箱边界 −π..π 共 12 箱；误差为分布无关的中位数 95% 置信区间（序统计量）。"
             "与 V3 的交叉核对：逐 (电荷,|η|) 组中位数差近似常数（−0.68…−2.42×10⁻³），"
             "去常数后逐箱差 ≤2.1×10⁻⁴，一阶谐振幅相差 1–3%。")

    d = load_rk_phi()
    grid = d["grid"]
    x = _centers(d["edges_phi"])
    cmap = plt.get_cmap(f1.SEQUENTIAL)
    cols = [cmap(v) for v in np.linspace(0.08, 0.82, 4)]
    marks = list(f1.MARKERS[:4])
    eta_ranges = [(0.0, 0.6), (0.6, 1.2), (1.2, 1.8), (1.8, 2.4)]

    fig, axes = f1.figure("full", 1, 2, sharey=True)
    for k, (ch, ax) in enumerate(zip((1, -1), axes)):
        for i in range(4):
            g = grid[(ch, i)]
            y = g["med"] * 1e3
            err = np.vstack([(g["med"] - g["lo"]) * 1e3, (g["hi"] - g["med"]) * 1e3])
            ax.errorbar(x, y, yerr=err, color=cols[i], marker=marks[i], ms=4.8,
                        lw=1.2, capsize=2.0,
                        label=r"$%.1f\leq|\eta|<%.1f$" % eta_ranges[i])
        ax.axhline(0.0, color="#7f7f7f", lw=0.9, ls=(0, (4, 3)))
        _phi_axis(ax)
        ax.set_xlabel(r"gen $\phi$ [rad]")
        ax.set_title(r"$\mu^+$ (reco charge)    $15\leq p_T<40$ GeV" if ch == 1
                     else r"$\mu^-$ (reco charge)    $15\leq p_T<40$ GeV", fontsize=12)
        if k == 0:
            ax.set_ylabel(r"median $r_k$  $[10^{-3}]$")
            f1.legend(ax, loc="upper left", ncol=2)
    f1.save(fig, "2_05_rk_phi_modulation")


# ================================================================ 2_06 dmm vs phi
def item_2_06():
    f1.begin(
        "2_06", kind="fig",
        title_zh="Z 峰位相对移动 δm/m 随 μ φ 的形态：数据 vs MC，按带符号 η 分 4 组（μ⁺ / μ⁻）",
        ppt=PPT,
        note=("δm/m=(μ_bin−μ_ref)/μ_ref（无量纲）；点是 12 个 φ 箱的拟合峰位，误差只含统计。"
              "大 |η| 区 MC 的一阶傅里叶振幅远大于数据：正 η 端 (1.2<η<2.4) 达 8.9–9.1 倍，"
              "负 η 端 (−2.4<η<−1.2) 为 1.9–2.4 倍，中心区约 1.0–1.1 倍。"
              "注意：两侧样本不同（数据为全部数据对，MC 为 12353 DYJets 单样本；"
              "E1 上游统计未按 split 划分，且不涉及 r_k 残差），"
              "12 点正弦拟合的 χ²/ndf 普遍远大于 1（A 只取 cos+sin 一阶分量，误差是下界）；"
              "图中 MC 逐 φ 箱值取自 E1_fit_mc_z.json（结构汇总表的 dmm_mc 列在 4 个 η 组完全相同、"
              "可疑，已弃用并上报，T8a-r3 Y8 核查中）。"
              "T4 E1 统计早于 PREREG，可能含 test 行；不评估任何模型，不影响 G2。"),
        status_label="E1 形态振幅：仅一阶傅里叶分量；数据取自上游 dimuon_anchor；MC 逐箱值取 E1_fit_mc_z.json",
    )
    e1 = f1.load_json("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_charge_phi_eta_structure.json",
                      "amplitude_by_eta / shape_model")
    fd = f1.load_json("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_data.json", "bins.z[*].dmm / dmm_err")
    fm = f1.load_json("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_mc_z.json", "bins[*].dmm / dmm_err")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T4_STATUS_E1.md", "§4-§5 拟合规模与 A 的含义/误差/χ² caveat", "")
    f1.extra("A=sqrt(a1²+a2²)，φ0=atan2(−a2,a1)；参考峰位的不确定度被 a0 吸收，不计入 A。"
             "逐 φ 箱 δm/m 取自 E1_fit_data.json(bins.z) 与 E1_fit_mc_z.json(bins) 的拟合输出；"
             "结构汇总表 z_bin_by_bin_data_minus_mc 的 dmm_mc 列在各 η 组完全相同（等于 1.2<η<2.4 的值），"
             "与逐 η 振幅表矛盾，故不用于本图。")

    amp = {(r["group"], r["role"], r["eta_idx"]): r for r in e1["amplitude_by_eta"]}
    d_rows = [r for r in fd["bins"]["z"] if r["phi_idx"] is not None]
    m_rows = [r for r in fm["bins"] if r["phi_idx"] is not None]

    fig, axes = f1.figure("full", 2, 2)
    for eta in range(4):
        ax = axes[eta // 2][eta % 2]
        for cat, role, col, filled, lab in [
                ("a", "plus", "k", True, r"Data $\mu^+$"),
                ("b", "minus", "k", False, r"Data $\mu^-$"),
                ("a", "plus", C_MC, True, r"MC $\mu^+$"),
                ("b", "minus", "#6baed6", False, r"MC $\mu^-$")]:
            src_rows = d_rows if lab.startswith("Data") else m_rows
            sel = [r for r in src_rows
                   if r["category"] == cat and r["role"] == role and r["eta_idx"] == eta]
            if not sel:
                continue
            xs = np.array([0.5 * (r["phi_lo"] + r["phi_hi"]) for r in sel])
            ys = np.array([r["dmm"] for r in sel]) * 1e3
            es = np.array([r["dmm_err"] for r in sel]) * 1e3
            ax.errorbar(xs, ys, yerr=es, color=col, lw=1.0, capsize=1.8,
                        marker="o", ms=4.2,
                        mfc=(col if filled else "none"), mec=col, mew=1.0, label=lab)
        ax.axhline(0.0, color="#7f7f7f", lw=0.9, ls=(0, (4, 3)))
        _phi_axis(ax)
        ax.set_ylim(-6.8, 6.8)
        ax.set_xlabel(r"$\phi$ [rad]")
        ax.set_ylabel(r"$\delta m/m$  $[10^{-3}]$")
        lo = -2.4 + 1.2 * eta
        hi = lo + 1.2
        a_p = amp[("z", "plus", eta)]["A"]
        a_m = amp[("z", "minus", eta)]["A"]
        ap_p = amp[("z_mc", "plus", eta)]["A"]
        ap_m = amp[("z_mc", "minus", eta)]["A"]
        ax.set_title(r"$%.1f<\eta_{\mu}<%.1f$" % (lo, hi), fontsize=12)
        ax.text(0.03, 0.055,
                r"$A_{\mathrm{MC}}/A_{\mathrm{data}}$ = %.1f ($\mu^+$), %.1f ($\mu^-$)"
                % (ap_p / a_p, ap_m / a_m),
                transform=ax.transAxes, fontsize=11, va="bottom", ha="left",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5))
        if eta == 0:
            f1.legend(ax, loc="upper left", ncol=2, fontsize=10.5)
    f1.save(fig, "2_06_zpeak_shift_vs_phi_eta")


# ================================================================ 2_07 charge misid table
def item_2_07():
    f1.begin(
        "2_07", kind="tab",
        title_zh="电荷误判率：口径 A（无 |dxy| 切）与 B（|dxy|<0.05 cm），含 D4 网格内外与最大格",
        ppt=PPT,
        note=("q_gen = −sign(GenPart_pdgId)，误判 = reco 电荷 ≠ gen 电荷；样本为 12353 全树的、"
              "gen |pdgId|=13 且 ΔR(reco,gen)<0.1 的 μ（不用 split 划分，不涉及任何残差指标）。"
              "B 口径把误判率压低约 4.7 倍（7.20→1.53 ×10⁻⁴），说明误判几乎全部来自大 |dxy| 的假匹配。"
              "T4 E2 统计早于 PREREG，可能含 test 行；不评估任何模型，不影响 G2。"),
        status_label="T4 E2（2026-11-06）",
    )
    e2 = f1.load_json("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E2_charge_misid.json",
                      "tables.no_dxy_cut / tables.pass_dxy_lt_0.05 / definition")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T4_STATUS_E23.md", "E2 小节", "口径与定义说明")

    rows = []

    def _pipe_free(s):
        return (s.replace("|eta|", "eta").replace("$|\\eta|$", "eta")
                .replace("pT_gen", "pT").replace("|", ""))

    for key, cal in (("no_dxy_cut", "A（不切 dxy）"), ("pass_dxy_lt_0.05", "B（dxy < 0.05 cm）")):
        t = e2["tables"][key]
        for label, node in (("全匹配 (all matched)", t["all_matched_total"]),
                            ("D4 网格内 (20 格)", t["grid_total"]),
                            ("网格外 (outside)", t["outside_grid"]),
                            ("最大格: " + _pipe_free(t["largest_cell"]["label_pretty"]),
                             t["largest_cell"])):
            n = int(node["N"])
            k = int(node["k"])
            frac = float(node["frac"])
            rows.append(["12353 DYJetsToLL", cal, label, n, k, round(frac * 1e4, 2),
                         round(float(node["ci_low"]) * 1e4, 2),
                         round(float(node["ci_high"]) * 1e4, 2),
                         float("%.2f" % (100.0 * frac))])
    headers = ["样本", "口径", "子集", "N (配对)", "k (电荷误判)", "误判率 ×10⁻⁴",
               "95% CI 低 ×10⁻⁴", "95% CI 高 ×10⁻⁴", "误判率 [%]"]
    f1.save_table("2_07_charge_misid_rate", headers, rows,
                  caption="表 2_07 电荷误判率（来源：verify/T4/E2_charge_misid.json → "
                          "tables.*；95% CI 为 Clopper-Pearson 精确区间；"
                          "早于 PREREG，可能含 test 行；不评估任何模型，不影响 G2）")


# ================================================================ 2_08 z peak data vs mc
def item_2_08():
    f1.begin(
        "2_08", kind="fig",
        title_zh="数据 vs MC 的 Z 峰：峰位与峰宽（按 |η| 分 4 组，另给 |η| 全含样本）",
        ppt=PPT,
        note=("数据峰位比 MC 低 0.13–0.15 GeV（|η| 全含：90.715 vs 90.850 GeV），"
              "峰宽比：σ68 比值 1.071（全含）、BW⊗Gauss 拟合的高斯宽度比 1.091，"
              "且比值随 |η| 增大从 1.078 降到 1.058；前向组两类宽度都明显更大。"
              "注意 MC 是单一 DYJets 样本而数据含全部过程，差异不能直接当作探测器效应。"),
        status_label="数据取自上游 dimuon_anchor Run2012BC；MC 为 12353 单样本",
    )
    v6 = f1.load_json("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/V6_zpeak_data_vs_mc.json",
                      "classes.{all,eta_*}：median_*/sigma68_*/fit_data/fit_mc")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T3_DATA_VERIFICATION_REPORT.md", "V6 Z 峰数据 vs MC", "数字与 JSON 一致")
    f1.extra("σ68=(q84−q16)/2，窗 81–101 GeV；高斯宽度来自 BW(M_Z,Γ_Z)⊗Gauss+线性本底拟合（76–106 GeV）；"
             "两类宽度都是 reco 级量，未做分辨率/尺度修正。")

    keys = ["eta_0p0_0p6", "eta_0p6_1p2", "eta_1p2_1p8", "eta_1p8_2p4", "all"]
    labs = ["0.0–0.6", "0.6–1.2", "1.2–1.8", "1.8–2.4", "all"]
    cl = [v6["classes"][k] for k in keys]
    xs = np.arange(len(keys))

    fig, axes = f1.figure("full", 1, 2)

    ax = axes[0]
    md = [c["median_data"] for c in cl]
    mm = [c["median_mc"] for c in cl]
    ed = [c["median_data_err"] for c in cl]
    em = [c["median_mc_err"] for c in cl]
    ax.errorbar(xs - 0.07, md, yerr=ed, color="k", marker="o", ms=5, lw=1.2, capsize=2.0,
                label="Data")
    ax.errorbar(xs + 0.07, mm, yerr=em, color=C_MC, marker="s", ms=5, lw=1.2, capsize=2.0,
                label="MC (12353 DYJets)")
    ax.axhline(91.1876, color="#7f7f7f", lw=0.9, ls=(0, (4, 3)))
    ax.text(0.98, 0.95, r"dashed: $M_Z$ = 91.1876 GeV", transform=ax.transAxes,
            fontsize=11, color="#555555", ha="right", va="top")
    ax.set_xticks(xs)
    ax.set_xticklabels(labs)
    ax.set_xlabel(r"$|\eta|$ bin (both muons)")
    ax.set_ylabel(r"median $m_{\mu\mu}$ [GeV]")
    ax.set_xlim(-0.5, len(keys) - 0.5)
    f1.legend(ax, loc="lower left")
    ax.set_title("(a) Peak position", fontsize=12)

    ax = axes[1]
    s68d = [c["sigma68_data"] for c in cl]
    s68m = [c["sigma68_mc"] for c in cl]
    e68d = [c["sigma68_data_err"] for c in cl]
    e68m = [c["sigma68_mc_err"] for c in cl]
    gwd = [c["fit_data"]["gauss_width_GeV"] for c in cl]
    gwm = [c["fit_mc"]["gauss_width_GeV"] for c in cl]
    egwd = [c["fit_data"]["gauss_width_err_GeV"] for c in cl]
    egwm = [c["fit_mc"]["gauss_width_err_GeV"] for c in cl]
    ax.errorbar(xs - 0.07, s68d, yerr=e68d, color="k", marker="o", ms=5, lw=1.2, capsize=2.0,
                label=r"Data, $\sigma_{68}$")
    ax.errorbar(xs + 0.07, s68m, yerr=e68m, color=C_MC, marker="s", ms=5, lw=1.2, capsize=2.0,
                label=r"MC, $\sigma_{68}$")
    ax.errorbar(xs - 0.07, gwd, yerr=egwd, color="k", marker="o", ms=5, lw=1.2, capsize=2.0,
                mfc="none", ls=(0, (5, 3)), label=r"Data, Gaussian $\sigma$")
    ax.errorbar(xs + 0.07, gwm, yerr=egwm, color=C_MC, marker="s", ms=5, lw=1.2, capsize=2.0,
                mfc="none", ls=(0, (5, 3)), label=r"MC, Gaussian $\sigma$")
    ax.set_xticks(xs)
    ax.set_xticklabels(labs)
    ax.set_xlabel(r"$|\eta|$ bin (both muons)")
    ax.set_ylabel("Peak width [GeV]")
    ax.set_xlim(-0.5, len(keys) - 0.5)
    ax.set_ylim(0.8, 5.45)
    f1.legend(ax, loc="upper left", fontsize=10.5, ncol=2, handlelength=1.6)
    ax.text(0.03, 0.76,
            r"$\sigma_{68}$ ratio = %.3f" % cl[-1]["sigma68_ratio"] + "\n" +
            r"Gaussian $\sigma$ ratio = %.3f" % (gwd[-1] / gwm[-1]),
            transform=ax.transAxes, fontsize=11, va="top", ha="left",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5))
    ax.set_title("(b) Peak width", fontsize=12)

    f1.save(fig, "2_08_zpeak_data_vs_mc")


# ================================================================ 2_09 full-range spectrum
def item_2_09():
    f1.begin(
        "2_09", kind="fig",
        title_zh="数据双 μ 不变质量全景谱（2–150 GeV，双对数，对数等宽 bin）",
        ppt=PPT,
        note=("同一上游 dimuon_pairs_v1（74,624,201 对）的全景谱：2–150 GeV 用 300 个对数等宽 bin"
              "（每 bin 约 1.45% 宽），横轴与纵轴均为对数坐标（空 bin 不画）。"
              "J/ψ、ψ(2S)、Υ(1S,2S,3S) 与 Z 峰在同一张图上可见，是任务书第 1 条要求另做的全景版本。"),
        status_label="上游 dimuon_anchor 数据（dimuon_pairs_v1，74,624,201 对）",
    )
    f1.src(UPSTREAM_PAIRS + "/part-*.npz", "m（对级不变质量，GeV；19 个 shard 全部读取）",
           "仅读 m 列做直方图，不重新选事例")
    d = load_data_mass()
    fig, ax = f1.figure("full")
    e = d["e_log"]
    x = np.sqrt(e[:-1] * e[1:])
    y = np.where(d["h_log"] > 0, d["h_log"], np.nan)
    ax.step(x, y, where="mid", color="k", lw=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(2.0, 150.0)
    ax.set_ylim(0.7, float(np.nanmax(d["h_log"])) * 8.0)
    ax.set_xticks([2, 3, 5, 10, 20, 50, 100, 150])
    ax.set_xticklabels(["2", "3", "5", "10", "20", "50", "100", "150"])
    ax.set_xlabel(r"$m_{\mu\mu}$ [GeV]")
    ax.set_ylabel("Pairs / log-spaced bin")
    _mass_markers(ax, (2.0, 150.0))
    ax.set_title("(a) 2–150 GeV, logarithmic bins", fontsize=12)
    f1.save(fig, "2_09_full_range_mass_log")


# ---------------------------------------------------------------- driver
ITEMS = [
    ("2_01", "tab", item_2_01, "数据集与口径行数总览"),
    ("2_02", "fig", item_2_02, "数据双 μ 不变质量谱"),
    ("2_03", "fig", item_2_03, "口径效应"),
    ("2_04", "fig", item_2_04, "TTbar Δφ 长尾"),
    ("2_05", "fig", item_2_05, "r_k 随 φ 的调制"),
    ("2_06", "fig", item_2_06, "Z 峰位随 φ 的形态"),
    ("2_07", "tab", item_2_07, "电荷误判率"),
    ("2_08", "fig", item_2_08, "Z 峰数据 vs MC"),
    ("2_09", "fig", item_2_09, "数据双 μ 不变质量全景谱"),
]


def main():
    import time
    for iid, kind, fn, title in ITEMS:
        t0 = time.time()
        f1.guard(iid, fn, title_zh=title, ppt=PPT, kind=kind)
        print("  [%s] %.1f s" % (iid, time.time() - t0))
    print("DONE")


if __name__ == "__main__":
    main()
