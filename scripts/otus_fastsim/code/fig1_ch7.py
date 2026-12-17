#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""FIG1 chapter 7 -- data vs the uncorrected prediction (T8a-r V8) and the
Upsilon T8a-r2 W3 full-component check.

Read-only inputs; no fits, no new physics.  Every number is a lightweight
re-combination of values already stored in
  verify/T8a-r/V8_uncorrected.json          (prediction/data anchors, rel values)
  verify/T8a-r2/W3_upsilon_full.json        (Upsilon 1S+2S+3S joint model, rel values)
  work/anchors/data_hist_v2.npz             (data dimuon mass histograms, 20 cells)
  work/w3_hist/ups1s_{1S,2S,3S}_plain.npz   (W3 full-component signal templates)
  work/v8_hist/ups1s_fsr_v8.npz             (old 1S-only Upsilon template)
  docs/T8a-r_REPORT.md                      (Z e0_p3 truncated line shape, section 9.4)
  docs/errata.md                            (E07/E11 Z usable cells, E12 FSR definition)
  repo/src/otus_fastsim/anchors/cells.py    (D48 cell grid)

Definitions used everywhere: rel = (pred - data) / data, in percent.
Branch "bkg" = signal + data-fit background (nominal); "nobkg" = pure signal;
"nofsr" = x = 1, dtheta = 0, plus the data background.
The FSR width effect (7_03) is
  [(pred with FSR) - (pred without FSR)] / sigma(data)
  = rel_sigma(bkg) - rel_sigma(nofsr),  in percentage points (pp).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig1_common as f1

f1.limit_threads(2)

# ------------------------------------------------------------------ inputs
V8_PATH = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V8_uncorrected.json"
W3_PATH = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r2/W3_upsilon_full.json"
DATA_HIST = "D:/otus_program_data/otus_fastsim/anchors/data_hist_v2.npz"
W3_HIST = {
    "1S": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r2_w3_hist/ups1s_1S_plain.npz",
    "2S": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r2_w3_hist/ups1s_2S_plain.npz",
    "3S": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r2_w3_hist/ups1s_3S_plain.npz",
}
V8_HIST = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r_v8_hist/ups1s_fsr_v8.npz"
REPORT_PATH = "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a-r_REPORT.md"
ERRATA_PATH = "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/errata.md"
CELLS_PATH = "C:/Users/AhrixMarin/Desktop/otus_program/src/otus_fastsim/anchors/cells.py"

ETA_EDGES = [0.0, 0.6, 1.2, 1.8, 2.4]
PT_EDGES = [3.5, 5.0, 8.0, 15.0, 40.0, 200.0]
ETA_LABELS = ["0-0.6", "0.6-1.2", "1.2-1.8", "1.8-2.4"]

REGIONS = {
    "jpsi":  dict(tex=r"$J/\psi$",        ipts=(1, 2, 3)),
    "psi2s": dict(tex=r"$\psi(2S)$",      ipts=(1, 2, 3)),
    "ups1s": dict(tex=r"$\Upsilon(1S)$",  ipts=(1, 2, 3)),
    "z":     dict(tex="Z",                ipts=(3, 4)),
}
RES_ORDER = ["jpsi", "psi2s", "ups1s", "z"]
RES_COLORS = {r: f1.CYCLE[i] for i, r in enumerate(RES_ORDER)}
RES_MARKERS = {"jpsi": "o", "psi2s": "s", "ups1s": "^", "z": "D"}

REV_701 = ("Z 列只用 6 个可用格（剔除 e0_p3、e3_p3；errata E07/E11）；"
           "Upsilon 列由单 CB 诊断改为 T8a-r2 W3 全成分（1S+2S+3S）结果，"
           "图注与状态标签同步，单 CB 诊断撤销。")
REV_703 = ("FSR 宽度效应改为统一定义 [(pred 有 FSR) - (pred 无 FSR)]/sigma(data) "
           "= rel_sigma(bkg) - rel_sigma(nofsr)，单位百分点，与 7_01 同分母；"
           "Z 只用 6 个可用格。")
REV_704 = ("Upsilon 行改为 T8a-r2 W3 全成分（1S+2S+3S，均值 -8.1%），撤销单 CB 行；"
           "Z 只用 6 个可用格；新增 FSR 宽度效应行（新定义，单位 pp）。")


def _load():
    with open(f1.ROOT / V8_PATH, "r", encoding="utf-8") as fh:
        v8 = json.load(fh)
    with open(f1.ROOT / W3_PATH, "r", encoding="utf-8") as fh:
        w3 = json.load(fh)
    return v8, w3


V8, W3 = _load()


def _cell(reg, cell):
    return V8["regions"][reg]["cells"][cell]


def _cell_idx(cell):
    """D48 cell index = ieta * 5 + ipt, parsed from the label e<ieta>_p<ipt>."""
    return int(cell[1]) * 5 + int(cell[4:])


def _usable(reg, cell):
    if not _cell(reg, cell).get("usable"):
        return False
    if reg == "z":
        return _cell_idx(cell) in f1.Z_USABLE_CELLS
    return True


def _rel(reg, cell, branch, which):
    r = _cell(reg, cell)["rel"][branch]
    return float(r["rel_mu_pct"] if which == "mu" else r["rel_sigma_pct"])


def _w3_cell(cell):
    return W3["cells"][cell]


def _w3_ok(cell):
    return bool(_w3_cell(cell).get("usable"))


def _w3_rel(cell, which):
    r = _w3_cell(cell)["pred_plain"]
    return float(r["rel_mu_pct"] if which == "mu" else r["rel_sigma_pct"])


def _value(reg, cell, which, branch="bkg"):
    """Relative peak-position or width deviation for one cell."""
    if reg == "ups1s":
        return _w3_rel(cell, which)
    return _rel(reg, cell, branch, which)


def _fsr_effect_pp(reg, cell):
    """[(pred with FSR) - (pred without FSR)] / sigma(data), in pp."""
    return _rel(reg, cell, "bkg", "sigma") - _rel(reg, cell, "nofsr", "sigma")


def _cell_ids(reg):
    ipts = REGIONS[reg]["ipts"]
    return [["e%d_p%d" % (ie, ip) for ip in ipts] for ie in range(4)]


def _all_cells(reg):
    return [c for row in _cell_ids(reg) for c in row]


def _pt_labels(reg):
    return ["%g-%g" % (PT_EDGES[i], PT_EDGES[i + 1]) for i in REGIONS[reg]["ipts"]]


def _stats(vals):
    a = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
    if a.size == 0:
        return None
    return dict(n=int(a.size), min=float(a.min()), mean=float(a.mean()),
                max=float(a.max()))


def _rr(v, nd=2):
    return float(round(float(v), nd))


# ------------------------------------------------------------------ 7_01
def fig_7_01():
    f1.begin(
        "7_01", kind="fig",
        title_zh="未修正预测与数据的相对差异：峰位与宽度（重点图）",
        ppt="第7章 数据与未修正预测",
        note=("T8a-r V8 的未修正预测与数据锚点逐格比较：上排峰位、下排宽度，每个共振一列。"
              "J/psi、psi(2S) 与 Z 的宽度偏差明显为负（约 -12%、-6%、-14%），Upsilon 改用 "
              "T8a-r2 W3 全成分（1S+2S+3S，同一联合模型两侧）后为 -5.4% 至 -12.6%（均值 -8.1%）。"),
        status_label=("B0 占位，非最终；V8 名义（加本底）分支；Z 只用 6 个可用格（剔除 e0_p3、e3_p3）；"
                      "Upsilon 列用 T8a-r2 W3 全成分，单 CB 诊断已撤销"),
        extra=("rel = (pred - data)/data x 100；pred 取 V8 单元格 bkg 分支的 mu/sigma，data 取同格 "
               "data.mu/sigma；Upsilon 列改取 W3_upsilon_full.json 的 pred_plain.rel_mu_pct/"
               "rel_sigma_pct（1S+2S+3S 联合模型）。不可用格（V8 usable=false，以及 Z 非 6 个可用格者）"
               "留灰色并标 n/a。"),
        revision=REV_701)
    f1.src(V8_PATH, "regions.<res>.cells.<cell>.rel.bkg.{rel_mu_pct,rel_sigma_pct}",
           note="未修正预测相对数据锚点的偏差（名义分支）")
    f1.src(V8_PATH, "regions.<res>.cells.<cell>.usable",
           note="格可用性标记；不可用格不参与画图")
    f1.src(W3_PATH, "cells.<cell>.pred_plain.{rel_mu_pct,rel_sigma_pct}",
           note="Upsilon W3 全成分（1S+2S+3S）相对数据锚点的偏差（第四列）")
    f1.src(W3_PATH, "cells.<cell>.usable",
           note="W3 可用格标记（8/12；ipt=1 的 4 格不可用）")
    f1.src(REPORT_PATH, "section 9.4", note="Z e0_p3 线形在 94 GeV 以上截断，宽度不可用")
    f1.src(ERRATA_PATH, "E07, E11", note="Z 可用 6 格：e0_p4, e1_p3, e1_p4, e2_p3, e2_p4, e3_p4")
    f1.src(CELLS_PATH, "ETA_EDGES, PT_EDGES", note="D48 格定义：mean |eta| x mean pT of the two muons")

    fig, axes = f1.figure("full", 2, 4)
    fig.set_layout_engine("constrained", rect=(0.095, 0.158, 0.875, 0.810))
    cmap = f1.diverging_cmap().copy()
    cmap.set_bad("#d6d6d6")

    specs = [
        dict(key="mu", vmin=-1.0, vmax=1.0, fmt="%+.2f", cbl="peak position [%]"),
        dict(key="sigma", vmin=-18.0, vmax=18.0, fmt="%+.1f", cbl="width [%]"),
    ]
    ims = []
    ncols = {r: len(REGIONS[r]["ipts"]) for r in RES_ORDER}
    for j, reg in enumerate(RES_ORDER):
        cells = _cell_ids(reg)
        for i, spec in enumerate(specs):
            ax = axes[i, j]
            data = np.full((4, ncols[reg]), np.nan)
            for ie in range(4):
                for ip, cell in enumerate(cells[ie]):
                    if _usable(reg, cell):
                        data[ie, ip] = _value(reg, cell, spec["key"])
            masked = np.ma.masked_invalid(data)
            im = ax.imshow(masked, origin="lower", aspect="auto",
                           interpolation="nearest", cmap=cmap,
                           vmin=spec["vmin"], vmax=spec["vmax"])
            ims.append(im)
            ax.set_xticks(range(ncols[reg]))
            ax.set_xticklabels(_pt_labels(reg), fontsize=11)
            ax.set_yticks(range(4))
            if j == 0:
                ax.set_yticklabels(ETA_LABELS, fontsize=11)
            else:
                ax.set_yticklabels([])
            ax.set_xticks(np.arange(-0.5, ncols[reg], 1), minor=True)
            ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=1.2)
            ax.tick_params(which="minor", length=0)
            ax.tick_params(axis="both", length=3)
            if i == 1:
                ax.set_xlabel(r"mean $p_T^{\mu\mu}$ [GeV]", fontsize=11.5)
            for ie in range(4):
                for ip in range(ncols[reg]):
                    v = data[ie, ip]
                    if not np.isfinite(v):
                        ax.text(ip, ie, "n/a", ha="center", va="center",
                                fontsize=11, color="#4d4d4d")
                        continue
                    norm = (v - spec["vmin"]) / (spec["vmax"] - spec["vmin"])
                    col = "white" if abs(norm - 0.5) > 0.36 else "black"
                    ax.text(ip, ie, spec["fmt"] % v, ha="center", va="center",
                            fontsize=11, color=col)
            if i == 0:
                title = REGIONS[reg]["tex"]
                if reg == "ups1s":
                    title += "\n(W3 full component)"
                elif reg == "z":
                    title += "\n(6 of 8 cells usable)"
                ax.set_title(title, fontsize=11.5)
    for i, spec in enumerate(specs):
        cb = fig.colorbar(ims[i], ax=axes[i, :].tolist(), location="right",
                          fraction=0.032, pad=0.010, aspect=24)
        cb.set_label(spec["cbl"], fontsize=11)
        cb.ax.tick_params(labelsize=11)

    fig.text(0.040, 0.560,
             "mean $|\\eta|$ of the two muons (dimensionless)",
             rotation=90, va="center", ha="center", fontsize=11.5)
    fig.text(0.032, 0.032,
             "B0 placeholder, not final.  Relative difference (pred $-$ data)/data per D48 cell.\n"
             "Grey: cell not usable (unconstrained fit; Z e0_p3 truncated above 94 GeV, report 9.4).\n"
             "Upsilon: 1S+2S+3S joint model (W3); single-CB diagnostic withdrawn.\n"
             "J/psi, psi(2S), Z: joint-table prediction (V8); Z uses 6 of 8 cells.",
             fontsize=11, ha="left", va="bottom", linespacing=1.25)
    f1.save(fig, "7_01_uncorrected_rel_heatmap")


# ------------------------------------------------------------------ 7_02
def fig_7_02():
    f1.begin(
        "7_02", kind="fig",
        title_zh="估计量不对称：加本底与不加本底的宽度偏差对比",
        ppt="第7章 数据与未修正预测",
        note=("同一批格的宽度偏差（pred - data)/data，横轴用「信号+数据本底」分支、纵轴用「纯信号」分支。"
              "37 个可用格里 31 个落在对角线 +-2 个百分点内；最大的偏离来自 psi(2S) e3_p2：纯信号拟合"
              "把宽度偏差推到 +24%，说明低统计格上估计量选择会显著改变结论。"),
        status_label="B0 占位，非最终；V8 bkg vs nobkg 分支；Z 只用 6 个可用格",
        extra="x = regions.<res>.cells.<cell>.rel.bkg.rel_sigma_pct；"
              "y = regions.<res>.cells.<cell>.rel.nobkg.rel_sigma_pct；只取 usable 格。")
    f1.src(V8_PATH, "regions.<res>.cells.<cell>.rel.{bkg,nobkg}.rel_sigma_pct",
           note="宽度偏差（%）两个估计量分支")
    f1.src(V8_PATH, "regions.<res>.cells.<cell>.usable", note="格可用性筛选")
    f1.src(REPORT_PATH, "section 9.4", note="Z e0_p3 线形截断，不参与比较")
    f1.src(CELLS_PATH, "ETA_EDGES, PT_EDGES", note="D48 格定义")

    fig, ax = f1.figure("half")
    fig.set_layout_engine("constrained", rect=(0.035, 0.040, 0.930, 0.925))
    lim = (-20.0, 27.0)
    xs = np.array(lim)
    ax.fill_between(xs, xs - 2.0, xs + 2.0, color="0.85", alpha=0.55,
                    linewidth=0, zorder=0)
    ax.plot(lim, lim, color="0.40", lw=1.2, ls="--", zorder=1)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal", adjustable="box")

    nsig = 0
    nall = 0
    for reg in RES_ORDER:
        px, py = [], []
        for cell in _all_cells(reg):
            if not _usable(reg, cell):
                continue
            x = _rel(reg, cell, "bkg", "sigma")
            y = _rel(reg, cell, "nobkg", "sigma")
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            px.append(x)
            py.append(y)
            nall += 1
            if abs(x - y) <= 2.0:
                nsig += 1
        ax.plot(px, py, linestyle="none", marker=RES_MARKERS[reg], ms=6.8,
                color=RES_COLORS[reg], mec="white", mew=0.6,
                label=REGIONS[reg]["tex"], zorder=3)

    tbox = dict(boxstyle="square,pad=0.2", fc="white", ec="none")
    ax.annotate("psi(2S) e3_p2", xy=(-4.21, 24.16), xytext=(0.8, 20.6),
                fontsize=11, color="0.25", ha="left", va="center", bbox=tbox,
                arrowprops=dict(arrowstyle="-", lw=0.7, color="0.45",
                                shrinkA=2, shrinkB=3))
    ax.annotate("psi(2S) e3_p3", xy=(7.31, 11.76), xytext=(23.0, 3.2),
                fontsize=11, color="0.25", ha="right", va="center", bbox=tbox,
                arrowprops=dict(arrowstyle="-", lw=0.7, color="0.45",
                                shrinkA=2, shrinkB=3))
    ax.annotate("Z e1_p4", xy=(-16.23, -12.16), xytext=(-10.2, -18.4),
                fontsize=11, color="0.25", ha="left", va="center", bbox=tbox,
                arrowprops=dict(arrowstyle="-", lw=0.7, color="0.45",
                                shrinkA=1, shrinkB=3))

    ax.set_xlabel(r"with data-fit background: (pred $-$ data)/data [%]", fontsize=11.5)
    ax.set_ylabel(r"pure signal: (pred $-$ data)/data [%]", fontsize=11.5)
    ax.set_title("Width deviation, with vs without\nthe data-fit background\n"
                 "%d / %d cells within $\\pm$2 pp (grey band)" % (nsig, nall),
                 fontsize=11.5)
    ax.tick_params(labelsize=11)
    f1.legend(ax, loc="lower right", fontsize=11, frameon=True, framealpha=0.9,
              handletextpad=0.4, borderpad=0.5)
    f1.save(fig, "7_02_background_vs_width_bias")


# ------------------------------------------------------------------ 7_03
FSR_YLABEL = r"$\Delta\sigma_{\mathrm{FSR}}/\sigma_{\mathrm{data}}$ [pp]"


def fig_7_03():
    f1.begin(
        "7_03", kind="fig",
        title_zh="FSR 对每格宽度的贡献（统一以数据宽度为分母）",
        ppt="第7章 数据与未修正预测",
        note=("每格给出 FSR 对宽度的影响：[(pred 有 FSR) - (pred 无 FSR)]/sigma(data) "
              "= rel_sigma(bkg) - rel_sigma(nofsr)，单位百分点。三个 onia 共振只有 0.8-4.7 pp"
              "（均值 1.4-1.9 pp），远不足以补上 J/psi 约 12% 的宽度缺口；Z 的 6 个可用格为 "
              "7.7-15.1 pp（均值 10.8 pp），但其拟合本身不稳定。"),
        status_label=("B0 占位，非最终；定义与 7_01 同分母（sigma_data），单位 pp；"
                      "Z 只用 6 个可用格（剔除 e0_p3、e3_p3）"),
        extra=("Delta sigma = rel_sigma(bkg) - rel_sigma(nofsr)，两项都以该格数据宽度为分母；"
               "数值上等于 [(pred_FSR - data) - (pred_noFSR - data)]/sigma_data。"
               "旧版除以 sigma_nofsr 的定义已废弃（errata E12）。"),
        revision=REV_703)
    f1.src(V8_PATH, "regions.<res>.cells.<cell>.rel.bkg.rel_sigma_pct",
           note="加 FSR 的宽度偏差（以数据宽度为分母）[%]")
    f1.src(V8_PATH, "regions.<res>.cells.<cell>.rel.nofsr.rel_sigma_pct",
           note="无 FSR 的宽度偏差（同一分母）[%]")
    f1.src(V8_PATH, "regions.<res>.cells.<cell>.usable", note="格可用性筛选")
    f1.src(ERRATA_PATH, "E07, E11, E12", note="Z 可用 6 格；FSR 宽度效应统一定义")
    f1.src(REPORT_PATH, "section 9.2", note="FSR 效应量级与 Z 拟合不稳定性")
    f1.src(CELLS_PATH, "ETA_EDGES, PT_EDGES", note="D48 格定义")

    fig, (ax1, ax2) = f1.figure("full", 1, 2,
                                gridspec_kw={"width_ratios": [2.05, 1.0]})
    fig.set_layout_engine("constrained", rect=(0.035, 0.105, 0.930, 0.860))

    groups = [("jpsi", 1, "12 cells"), ("psi2s", 2, "11 cells"),
              ("ups1s", 3, "8 cells")]
    for reg, x, nlab in groups:
        vals = [v for v in (_fsr_effect_pp(reg, c) for c in _all_cells(reg)
                            if _usable(reg, c)) if np.isfinite(v)]
        jit = np.linspace(-0.17, 0.17, len(vals)) if len(vals) > 1 else np.zeros(len(vals))
        ax1.plot(x + jit, vals, "o", ms=6.0, color=RES_COLORS[reg],
                 mec="white", mew=0.6, zorder=3)
        m = float(np.mean(vals))
        ax1.hlines(m, x - 0.30, x + 0.30, color="0.20", lw=1.6, zorder=1.5)
        ax1.text(x + 0.36, m, "%.1f pp" % m, va="center", ha="left", fontsize=11,
                 color="0.15")
    ax1.set_xlim(0.45, 3.80)
    ax1.set_ylim(0.0, 5.6)
    ax1.set_yticks([0, 1, 2, 3, 4, 5])
    ax1.set_xticks([1, 2, 3])
    ax1.set_xticklabels([r"$J/\psi$" + "\n(12 cells)",
                         r"$\psi(2S)$" + "\n(11 cells)",
                         r"$\Upsilon(1S)$" + "\n(8 cells)"], fontsize=11)
    ax1.set_ylabel(FSR_YLABEL, fontsize=11.5)
    ax1.set_title("Onia resonances: one point per cell", fontsize=11.5)
    ax1.tick_params(labelsize=11)

    zvals = [v for v in (_fsr_effect_pp("z", c) for c in _all_cells("z")
                         if _usable("z", c)) if np.isfinite(v)]
    zjit = np.linspace(-0.13, 0.13, len(zvals))
    ax2.plot(1.0 + zjit, zvals, "D", ms=6.0, color=RES_COLORS["z"],
             mec="white", mew=0.6, zorder=3)
    zm = float(np.mean(zvals))
    ax2.hlines(zm, 1.0 - 0.28, 1.0 + 0.28, color="0.20", lw=1.6, zorder=1.5)
    ax2.text(1.30, zm, "%.1f pp" % zm, va="center", ha="left", fontsize=11,
             color="0.15")
    ax2.set_xlim(0.42, 1.72)
    ax2.set_ylim(0.0, 17.5)
    ax2.set_yticks([0, 5, 10, 15])
    ax2.set_xticks([1.0])
    ax2.set_xticklabels(["Z\n(6 cells)"], fontsize=11)
    ax2.set_ylabel(FSR_YLABEL, fontsize=11.5)
    ax2.set_title("Z: fit unstable (6 cells)", fontsize=11.5)
    ax2.tick_params(labelsize=11)

    for ax in (ax1, ax2):
        ax.axhline(0.0, color="0.55", lw=0.8, ls=":")

    fig.text(0.032, 0.035,
             "Definition: [(pred with FSR) - (pred without FSR)] / sigma(data) "
             "= rel_sigma(bkg) - rel_sigma(nofsr) [pp].\n"
             "Same denominator as 7_01.  Z e0_p3 excluded (truncated line shape); "
             "Z uses 6 of 8 cells.",
             fontsize=11, ha="left", va="bottom", linespacing=1.3)
    print("7_03 Z pp:", ["%.2f" % v for v in zvals], "mean %.2f" % zm)
    f1.save(fig, "7_03_fsr_width_effect")


# ------------------------------------------------------------------ 7_04
def _stat_row(res_label, branch_label, reg, branch, remark=""):
    mus, sgs = [], []
    for cell in _all_cells(reg):
        if not _usable(reg, cell):
            continue
        mus.append(_rel(reg, cell, branch, "mu"))
        sgs.append(_rel(reg, cell, branch, "sigma"))
    smu = _stats(mus)
    ssg = _stats(sgs)
    if smu is None or ssg is None:
        return None
    return [res_label, branch_label, int(smu["n"]),
            "%.2f" % smu["min"], "%.2f" % smu["mean"], "%.2f" % smu["max"],
            "%.2f" % ssg["min"], "%.2f" % ssg["mean"], "%.2f" % ssg["max"], remark]


def _w3_row(res_label, remark=""):
    mus, sgs = [], []
    for cell in _all_cells("ups1s"):
        if not (_usable("ups1s", cell) and _w3_ok(cell)):
            continue
        mus.append(_w3_rel(cell, "mu"))
        sgs.append(_w3_rel(cell, "sigma"))
    smu = _stats(mus)
    ssg = _stats(sgs)
    if smu is None or ssg is None:
        return None
    return [res_label, "全成分 (W3)", int(smu["n"]),
            "%.2f" % smu["min"], "%.2f" % smu["mean"], "%.2f" % smu["max"],
            "%.2f" % ssg["min"], "%.2f" % ssg["mean"], "%.2f" % ssg["max"], remark]


def _fsr_row(res_label, reg, remark=""):
    vals = [_fsr_effect_pp(reg, c) for c in _all_cells(reg) if _usable(reg, c)]
    st = _stats(vals)
    if st is None:
        return None
    return [res_label, "FSR 宽度效应 [pp]", st["n"], "—", "—", "—",
            "%.2f" % st["min"], "%.2f" % st["mean"], "%.2f" % st["max"], remark]


def fig_7_04():
    f1.begin(
        "7_04", kind="tab",
        title_zh="未修正预测与数据的差异汇总（每个共振的最小、均值、最大）",
        ppt="第7章 数据与未修正预测",
        note=("逐格汇总未修正预测的峰位偏差与宽度偏差：J/psi 12 格、psi(2S) 11 格、"
              "Upsilon 8 格（T8a-r2 W3 全成分 1S+2S+3S）、Z 6 个可用格。"
              "最后四行是 FSR 宽度效应（单位 pp，与 7_03 同定义）。宽度负偏差从 J/psi 的 "
              "-12.0% 到 Upsilon 的 -8.1%，同一模型下仍然存在。"),
        status_label=("B0 占位，非最终；Upsilon 用 T8a-r2 W3 全成分；"
                      "Z 只用 6 个可用格（剔除 e0_p3、e3_p3）；FSR 行为新定义 pp"),
        extra=("rel = (pred - data)/data x 100。bkg = 信号 + 数据本底（名义），nobkg = 纯信号，"
               "nofsr = 无 FSR（x=1, dtheta=0）+ 数据本底。Upsilon 行取 "
               "W3_upsilon_full.json 的 cells.<cell>.pred_plain.rel_mu_pct/rel_sigma_pct；"
               "FSR 行 = rel_sigma(bkg) - rel_sigma(nofsr)，单位 pp。"),
        revision=REV_704)
    f1.src(V8_PATH, "regions.<res>.cells.<cell>.rel.{bkg,nobkg,nofsr}",
           note="逐格偏差，本表的统计量由此重算")
    f1.src(V8_PATH, "regions.<res>.cells.<cell>.usable", note="格可用性筛选")
    f1.src(W3_PATH, "cells.<cell>.pred_plain.{rel_mu_pct,rel_sigma_pct}",
           note="Upsilon W3 全成分逐格偏差（1S+2S+3S）")
    f1.src(W3_PATH, "summary.pred_plain", note="W3 区域汇总；均值 -8.09% 与本表一致")
    f1.src(ERRATA_PATH, "E07, E11, E12", note="Z 可用 6 格；FSR 宽度效应统一定义")
    f1.src(REPORT_PATH, "sections 9.2, 9.4", note="Z e0_p3 宽度不可用；FSR 效应量级")
    f1.src(CELLS_PATH, "ETA_EDGES, PT_EDGES", note="D48 格定义与可用格筛选")

    headers = ["共振", "分支", "N 格",
               "峰位 最小 [%]", "峰位 均值 [%]", "峰位 最大 [%]",
               "宽度 最小 [%]", "宽度 均值 [%]", "宽度 最大 [%]", "备注"]
    b_bkg = "信号+数据本底 (bkg)"
    b_nobkg = "纯信号 (nobkg)"
    b_nofsr = "无 FSR (nofsr)"
    rows = []
    for reg, lab in (("jpsi", r"$J/\psi$"), ("psi2s", r"$\psi(2S)$")):
        for br, blab, rem in (("bkg", b_bkg, ""), ("nobkg", b_nobkg, ""),
                              ("nofsr", b_nofsr, "x=1, dtheta=0")):
            rows.append(_stat_row(lab, blab, reg, br, remark=rem))

    rows.append(_w3_row(r"$\Upsilon(1S)$", "W3 全成分 1S+2S+3S"))

    for br, blab in (("bkg", b_bkg), ("nobkg", b_nobkg), ("nofsr", b_nofsr)):
        rows.append(_stat_row("Z", blab, "z", br, remark="6 个可用格"))

    for reg, lab in (("jpsi", r"$J/\psi$"), ("psi2s", r"$\psi(2S)$"),
                     ("ups1s", r"$\Upsilon(1S)$"), ("z", "Z")):
        rows.append(_fsr_row(lab, reg, remark="与 7_03 同定义"))

    caption = ("表 7_04　未修正预测与数据的差异汇总（rel = (pred - data)/data，单位 %）。"
               "每行给出所用格上的最小、均值、最大；N 格为参与统计的可用格数。B0 占位，非最终。"
               "Upsilon 行用 T8a-r2 W3 全成分（1S+2S+3S）联合模型；Z 只用 6 个可用格"
               "（剔除 e0_p3、e3_p3）；最后四行为 FSR 宽度效应，单位 pp，"
               "定义与 7_03 相同 = rel_sigma(bkg) - rel_sigma(nofsr)。")
    f1.save_table("7_04_uncorrected_rel_summary", headers, rows, caption=caption)
    for row in rows:
        print("7_04 |", " | ".join(str(v) for v in row))


# ------------------------------------------------------------------ 7_05
def _hist_arrays(path, key="hist", ekey="edges"):
    z = np.load(f1.ROOT / path)
    return np.asarray(z[key], dtype=float), np.asarray(z[ekey], dtype=float)


def _rebin(seg, i0, i1, ngrp=2):
    a = np.asarray(seg[i0:i1], dtype=float)
    n = (i1 - i0) // ngrp
    return a[: n * ngrp].reshape(n, ngrp).sum(axis=1)


def fig_7_05():
    f1.begin(
        "7_05", kind="fig",
        title_zh="Upsilon 区数据与全成分预测对比（中心格与前向格）",
        ppt="第7章 数据与未修正预测",
        note=("Upsilon(1S) 区两个代表格（中心 e0_p2、前向 e3_p3）的数据质量谱与 T8a-r2 W3 "
              "全成分预测（1S+2S+3S 联合模型 + 数据本底）对比；下图是 (data - W3)/W3 残差。"
              "信号模板按联合拟合产额归一后，全成分预测与数据在窗口内总产额比为 0.99（中心）/1.04（前向）；"
              "旧 1S-only 曲线在本窗口内与全成分相差 <1%。"),
        status_label=("B0 占位，非最终；T8a-r2 W3 全成分（1S+2S+3S，按联合拟合产额归一）+ 数据本底；"
                      "旧 1S-only 仅作对照；显示时并成 2 MeV/格"),
        extra=("数据：work/anchors/data_hist_v2.npz 的 hist_ups，行号 = ieta*5+ipt，1 MeV 格。"
               "npz 的 hist 行是未归一的核权重：全成分 = Σ_c (h_c/Σh_c)*W3.cells.<cell>.yields_counts[c]"
               "（c=1S,2S,3S）+ b0+b1*dx+b2*dx^2（dx = m - 9.75，参数取 cells.<cell>.background_params）；"
               "旧预测 = (v8h/Σv8h)*V8.cells.<cell>.data_yield_counts + 同一本底。x 窗 9.33-9.61 GeV。"))
    f1.src(DATA_HIST, "hist_ups[20,2500], edges_ups[2501], n_window_ups",
           note="数据 dimuon 质量谱（20 格，行 = ieta*5+ipt）")
    for comp, path in W3_HIST.items():
        f1.src(path, "hist[20,2500], edges, n_os",
               note="W3 全成分信号模板 %s（按数据联合拟合产额归一）" % comp)
    f1.src(V8_HIST, "hist[20,2500], edges", note="旧 1S-only Upsilon 模板（V8）")
    f1.src(W3_PATH, "cells.<cell>.{background_params,yields_counts,data,n_window}",
           note="本底多项式参数与数据联合拟合产额")
    f1.src(V8_PATH, "regions.ups1s.cells.<cell>.data_yield_counts",
           note="旧 1S-only 预测归一所用的 1S 产额")
    f1.src(CELLS_PATH, "ETA_EDGES, PT_EDGES", note="D48 格定义；行号 = ieta*5+ipt")

    data_hist, edges = _hist_arrays(DATA_HIST, "hist_ups", "edges_ups")
    w3h = {k: _hist_arrays(path)[0] for k, path in W3_HIST.items()}
    v8h, edges_v8 = _hist_arrays(V8_HIST)
    if edges.shape != edges_v8.shape or not np.allclose(edges, edges_v8):
        raise RuntimeError("histogram edges differ between data and prediction")

    lo, hi = 9.33, 9.61
    step = float(edges[1] - edges[0])
    i0 = int(round((lo - float(edges[0])) / step))
    i1 = int(round((hi - float(edges[0])) / step))
    xe = edges[i0:i1 + 1:2]
    xc = 0.5 * (xe[1:] + xe[:-1])
    centers = 0.5 * (edges[:-1] + edges[1:])

    fig, axes = f1.figure("full", 2, 2,
                          gridspec_kw={"height_ratios": [3.1, 1.1]})
    fig.set_layout_engine("constrained", rect=(0.075, 0.181, 0.880, 0.734))

    for c, lab in enumerate(("e0_p2", "e3_p3")):
        row = _cell_idx(lab)
        w3c = W3["cells"][lab]
        bp = w3c["background_params"]
        dx = centers - float(bp["x0"])
        bg = float(bp["b0"]) + float(bp["b1"]) * dx + float(bp["b2"]) * dx * dx
        comp = {k: w3h[k][row] for k in ("1S", "2S", "3S")}
        for k, h in comp.items():
            if h.sum() <= 0.0:
                raise RuntimeError("empty %s template in %s" % (k, lab))
        full = sum((h / h.sum()) * float(w3c["yields_counts"][k])
                   for k, h in comp.items()) + bg
        if v8h[row].sum() <= 0.0:
            raise RuntimeError("empty V8 template in " + lab)
        old = ((v8h[row] / v8h[row].sum())
               * float(V8["regions"]["ups1s"]["cells"][lab]["data_yield_counts"])
               + bg)

        d2 = _rebin(data_hist[row], i0, i1)
        f2 = _rebin(full, i0, i1)
        o2 = _rebin(old, i0, i1)

        ax = axes[0, c]
        hdata = ax.errorbar(xc, d2, yerr=np.sqrt(np.maximum(d2, 0.0)), fmt="o", ms=4.2,
                           color="black", ecolor="0.35", elinewidth=0.9, capsize=0,
                           label="Data", zorder=3)
        hfull, = ax.plot(xc, f2, color=f1.COLORS["B0"], lw=2.0,
                         label="W3 full component", zorder=2)
        hold, = ax.plot(xc, o2, color="0.40", lw=1.2, ls="--",
                        label="old 1S-only (V8)", zorder=3)
        ax.set_xlim(lo, hi)
        ax.set_ylabel("Pairs / 2 MeV", fontsize=11.5)
        ax.tick_params(labelsize=11)
        ax.tick_params(labelbottom=False)
        ieta = row // 5
        ipt = row % 5
        tag = "(a) central cell %s" if c == 0 else "(b) forward cell %s"
        ax.set_title(tag % lab + "\n"
                     + r"$%g<|\eta|<%g$, $%g<p_T<%g$ GeV" % (
                         ETA_EDGES[ieta], ETA_EDGES[ieta + 1],
                         PT_EDGES[ipt], PT_EDGES[ipt + 1]),
                     fontsize=11.5)
        if c == 0:
            handles = [hdata, hfull, hold]

        axr = axes[1, c]
        res = np.where(f2 > 0.0, 100.0 * (d2 - f2) / f2, np.nan)
        res_err = np.where(f2 > 0.0, 100.0 * np.sqrt(np.maximum(d2, 0.0)) / f2, np.nan)
        axr.errorbar(xc, res, yerr=res_err, fmt="o", ms=3.4, color="black",
                     ecolor="0.40", elinewidth=0.8, capsize=0, zorder=3)
        axr.axhline(0.0, color="0.30", lw=1.0, ls="--")
        axr.set_xlim(lo, hi)
        axr.set_xlabel(r"$m_{\mu\mu}$ [GeV]", fontsize=11.5)
        axr.set_ylabel("(data$-$W3)/W3 [%]", fontsize=11.5)
        axr.tick_params(labelsize=11)
        lim = max(6.0, 1.25 * float(np.nanmax(np.abs(res))))
        axr.set_ylim(-lim, lim)
        print("7_05 %s: data=%.0f full=%.0f old=%.0f" % (
            lab, d2.sum(), f2.sum(), o2.sum()))

    fig.legend(handles, [h.get_label() for h in handles], loc="upper center",
               bbox_to_anchor=(0.5, 0.968), ncol=3, frameon=False, fontsize=11,
               handlelength=1.5, columnspacing=1.8, handletextpad=0.6)
    fig.text(0.032, 0.031,
             "Upsilon(1S) region: data vs prediction; raw 1 MeV bins rebinned to 2 MeV for display.\n"
             "W3 full component = 1S+2S+3S joint model (normalised to joint-fit yields) "
             "+ data-fit background.\n"
             "Old 1S-only (V8) uses the same background; it differs from the full model by <1% here.\n"
             "Background: 39% (central) / 47% (forward) of window yield; "
             "T8a-r2 W3; B0 placeholder, not final.",
             fontsize=11, ha="left", va="bottom", linespacing=1.25)
    f1.save(fig, "7_05_upsilon_data_vs_w3")


# ------------------------------------------------------------------ main
PPT = "第7章 数据与未修正预测"


def main():
    f1.guard("7_01", fig_7_01,
             title_zh="未修正预测与数据的相对差异：峰位与宽度（重点图）",
             ppt=PPT, kind="fig")
    f1.guard("7_02", fig_7_02,
             title_zh="估计量不对称：加本底与不加本底的宽度偏差对比",
             ppt=PPT, kind="fig")
    f1.guard("7_03", fig_7_03,
             title_zh="FSR 对每格宽度的贡献（统一以数据宽度为分母）",
             ppt=PPT, kind="fig")
    f1.guard("7_04", fig_7_04,
             title_zh="未修正预测与数据的差异汇总（每个共振的最小、均值、最大）",
             ppt=PPT, kind="tab")
    f1.guard("7_05", fig_7_05,
             title_zh="Upsilon 区数据与全成分预测对比（中心格与前向格）",
             ppt=PPT, kind="fig")


if __name__ == "__main__":
    main()
