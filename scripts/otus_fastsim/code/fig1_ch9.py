#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""FIG1 progress figures -- chapter 8 (upstream dimuon_anchor) and chapter 9 (supplementary).

Task: docs/figures/progress_2026-11-07/ + docs/tables/progress_2026-11-07/.
Read-only inputs; no training, no evaluation, no sampling of any network.
Single process, at most 2 threads (T7b S9 training runs in parallel).
Every item records its source files and field paths through fig1_common.

Items
  8_01  table  FSR impact on upstream dimuon_anchor conclusions (round 8 only, D50)
  9_01  figure B0 metric z-scores against the permutation null reference
  9_02  table  model-side dxy-cut sensitivity (H5)
  9_03  table  prefix-vs-full dataset bias (J5)
  9_04  table  reproduction of the upstream legacy J/psi anchor table (U4)
  9_05  table  v1 -> v2 baseline parameter drift (S3)
  9_06  table  B5 early stop and B5 == B0e identity (S4 + J8)
  9_07  table  radiation-kernel round-trip precision (V5.1)
  9_08  table  MMD^2 dependence on the subsample size (H2)
  9_09  table  estimator toy validation (V4)
  9_10  table  Upsilon(1S) prior generator consistency (E5)
  9_11  table  Upsilon(1S) closure across E-chain variants (V7)
  9_12  table  errata summary E01-E12 (docs/errata.md)
"""

from __future__ import annotations

import json

import numpy as np

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import fig1_common as f1

f1.limit_threads(2)

R7 = "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/UPSTREAM_dimuon_anchor_round7_2026-11-07.md"
R8 = "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/UPSTREAM_dimuon_anchor_round8_2026-11-07.md"

PROC = {
    "12354_TTbar": "TTbar",
    "12355_W1JetsToLNu": "W+1J",
    "12356_W2JetsToLNu": "W+2J",
    "12357_W3JetsToLNu": "W+3J",
}
VAR_LABEL = {"r_k": "r_k", "d_eta": "d_eta", "d_phi": "d_phi"}
STAT_LABEL = {"med": "中位", "sigma68": "sigma68", "f3": "f3", "f5": "f5"}


# ------------------------------------------------------------------ helpers
def _peek(relpath: str):
    """Plain read (no provenance) used to compute note text before f1.begin."""
    with open(f1.ROOT / relpath, encoding="utf-8") as fh:
        return json.load(fh)


def _i(v) -> str:
    return f"{int(round(float(v))):,}"


def _e(v, nd: int = 2) -> str:
    return f"{float(v):.{nd}e}"


def _rng(lo, hi, nd: int = 2) -> str:
    return f"{float(lo):.{nd}f}–{float(hi):.{nd}f}"


def _num(v) -> str:
    """Integral floats without a trailing .0 (energy/eta bin edges)."""
    v = float(v)
    return f"{v:g}" if abs(v - round(v)) < 1e-9 else f"{v:g}"


# ================================================================== 8_01
def item_8_01() -> None:
    f1.begin(
        "8_01",
        kind="tab",
        title_zh="FSR 对上游 dimuon_anchor 结论的影响（按 D50 取第八轮）",
        ppt="第8章 上游 dimuon_anchor 的相关结论",
        note=(
            "汇报用：按 D50 只采用第八轮数字。a₀ 从加 FSR 前的 0.91% 变为第八轮的 0.5497%，"
            "固定总宽度下的 a₀ 区间为 0–0.550%，即 a₀ 可由 FSR＋共同尺度完全解释；prior 分支闭合"
            "从原 24/36 变为无 QED 16/21/12、有 QED 7/8/5，可用 prior 格变为 0/3/8。"
            "第七轮与第八轮的名义核定义相反（按 onium p̄T 三档 vs 粒子枪），第七轮数字只单列在"
            "“按 D50 不采用”列，不参与结论。"
        ),
        status_label="上游 dimuon_anchor 第八轮（数字转录，未复核）",
        revision="8_01 按 D50 只取第八轮（第七轮名义核定义相反，不采用；errata E06）；旧版保留为 _v1",
    )
    f1.src(R8, "I2 N_eff；I3 无 QED；I4 有 QED；I5 辐射核；I6 FSR 自洽（a₀、b、边际、区间、残差）；I7；收尾块（6 条论文句子建议、4 项人工决定）")
    f1.src(R7, "简答 6（0.64% 上限）；§3（a₀、η 斜率、角宽度、峰位）；收尾块 H7（22/36、8/36、a₀ 0.5497、b 3.725e-4、Fisher 边际）；§4（7 条建议）", "第七轮数字只列入“按 D50 不采用”列")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.6.md", "§2 决策 D50", "上游数字一律以第八轮及以后版本为准")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/errata.md", "E06", "8_01 应只取第八轮；第七轮若保留须单列并注明不采用")

    headers = [
        "类别",
        "量",
        "加 FSR 前（上游原值，参考）",
        "第八轮（加 FSR + 重训；D50 采用）",
        "第七轮（加 FSR，网络未重训；按 D50 不采用）",
        "来源小节",
    ]
    rows = [
        ["峰位", "J/ψ 锚点峰位偏移中 FSR 的份额", "锚点 −4.0 MeV", "—（未给出）", "62%（−2.5 / −4.0 MeV）", "第七轮 §3"],
        ["峰位", "Υ(1S) 锚点峰位偏移中 FSR 的份额", "锚点 −13.4 MeV", "—（未给出）", "52%（−7.0 / −13.4 MeV）", "第七轮 §3"],
        ["参数 a₀", "a₀ [%]（五参数族重拟合）", "0.91（区间 0.14–0.91）", "0.5497", "0.55（0.5497；−39%）", "第七轮 §3、收尾块；第八轮 I6"],
        ["参数 a₀", "固定总宽度下的 a₀ 区间 [%]", "0.14–0.91", "0–0.550", "0–0.55（a₀ 可完全由 FSR＋共同尺度解释）", "第七轮 §3；第八轮 I6"],
        ["参数 a₀", "a₀ 边际（固定 ρ）[%]", "—", "0.230", "0.2380", "第七轮 收尾块；第八轮 I6"],
        ["参数 a₀", "0.64% 上限是否仍成立", "成立", "—（未重述）", "成立且更保守", "第七轮 简答 6"],
        ["其它参数", "η 斜率（五参数族）", "0.43", "—（未给出）", "0.79（0.7864）", "第七轮 §3、收尾块"],
        ["其它参数", "b [GeV^-1]", "—", "3.584e-4（−3.8%）", "3.725e-4", "第七轮 收尾块；第八轮 I6"],
        ["其它参数", "b / σ_η / σ_φ 边际 [%]", "—", "1.49 / 2784.5 / 8.96e5", "1.4828 / 380.7 / 3.55e5（另项 0.0476 口径未注明，不引用）", "第七轮 收尾块；第八轮 I6"],
        ["其它参数", "两个角宽度（五参数族）", "基准", "—（未给出）", "下降 80–98%", "第七轮 §3"],
        ["辐射核", "核是否依赖 pair pT", "无 FSR 核", "否（粒子枪；J/ψ p5 0.98171/0.98112/0.98136，ψ(2S) 0.97853/0.97930/0.97814，Υ 0.96176/0.96273/0.96202）", "是（J/ψ p5 0.972→0.988）", "第七轮 §3；第八轮 I5"],
        ["辐射核", "名义核定义", "—", "粒子枪（与 pT 无关）；变体＝生产样本按 pair pT 三分位", "按 onium p̄T 三档分开", "第七轮 §3；第八轮 I5"],
        ["prior 闭合", "闭合格数（原 24/36）", "24/36", "无 QED 16/21/12（中位 16）；有 QED 7/8/5（中位 7）", "H2/H4/H6 阻塞，未给出", "第七轮 简答 1–3；第八轮 I3、I4"],
        ["prior 闭合", "可用 prior 格（J/ψ / ψ(2S) / Υ）", "—", "0 / 3 / 8（QED prior 0/3/8）", "5 / 8 / 9", "第七轮 简答 3；第八轮 I2"],
        ["prior 闭合", "|η| > 1.8 的偏差", "12–31%", "无 QED 1.2–62.5%；有 QED 1.1–87.0%", "H6 阻塞", "第七轮 简答 6；第八轮 I3、I4"],
        ["prior 闭合", "η 斜率（prior 分支，3 seed）", "−0.046", "无 QED +0.0881±0.0285 / +0.0372±0.0197 / +0.1644±0.0387；有 QED +0.1758±0.0540 / +0.1352±0.0529 / +0.1872±0.0625", "—", "第七轮 简答 6；第八轮 I3、I4"],
        ["prior 闭合", "ensemble 中位数 [区间]", "—", "无 QED 0.96698 [0.84734, 1.15335]；有 QED 1.03857 [0.92931, 1.12829]", "—", "第八轮 I3、I4"],
        ["prior 闭合", "bias_over_gap", "—", "无 QED 1.2459；有 QED 1.0664", "—", "第八轮 I3、I4"],
        ["prior 闭合", "最显著格（偏离/误差）", "—", "无 QED (1,1) 12.99（ratio 0.8473±0.0118）；有 QED (3,0) 4.95", "—", "第八轮 I3、I4"],
        ["prior 闭合", "N_eff（J/ψ, c）", "—", "3.5–5 47.2–90.5；5–8 19.5–42.8；8–15 3.2–7.1；15–40 0–1.0", "3.5–5 339.4–1335.6；5–8 68.0–240.4；8–15 4.3–8.1", "第七轮 简答 3；第八轮 I2"],
        ["FSR 自洽", "重训后的闭合格数（network，3 seed）", "原 21/30", "hist 9/7/9；soft 29/31/33", "hist 22/36；soft 8/36（网络未重训，FSR 被计两次）", "第七轮 §2、收尾块；第八轮 I6"],
        ["FSR 自洽", "训练残差（网络 / 五参数族）", "—", "网络 0.44–0.84%（max 3.29%）；五参数族 5.65%（max 10.10%）", "—", "第八轮 I6"],
        ["论文表述", "需要改动的论文句子数", "—", "6 条（保留 2 / 改数 0 / 改措辞 2 / 撤回 2）", "7 条（保留 2 / 改数 0 / 改措辞 4 / 撤回 1）", "第七轮 收尾块、§4；第八轮 收尾块"],
    ]
    f1.save_table(
        "8_01_fsr_impact_on_upstream_anchor",
        headers,
        rows,
        caption=(
            "表 8_01 按 PLAN v1.6 D50 只采用上游 dimuon_anchor 第八轮数字（加 FSR 并重训网络）。"
            "“加 FSR 前”列是上游原值，仅作对照；第七轮数字（加 FSR、网络未重训）单列在“按 D50 不采用”列，"
            "原因是两轮名义核定义相反（第七轮按 onium p̄T 三档，第八轮粒子枪＋按 pair pT 三分位的变体），不能混引（errata E06）。"
            "fastsim 侧不产生这些数字，本表只做转录；状态“上游 dimuon_anchor 第八轮（数字转录，未复核）”。"
        ),
    )


# ================================================================== 9_01
def item_9_01() -> None:
    ph = _peek("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/H4_b0_val_metrics.json")
    ct = ph["cell_table"]

    def zs(key):
        return np.array(
            [float(c[key]) for c in ct if c.get(key) is not None and abs(float(c[key])) < 100.0],
            dtype=float,
        )

    zo, zw, z3, z5 = zs("z_offset"), zs("z_width"), zs("z_d_f3"), zs("z_d_f5")
    f1.begin(
        "9_01",
        kind="fig",
        title_zh="B0 指标相对置换零参照的 z 分数（40 个 D4 格）",
        ppt="第9章 补充：B0 占位基线的统计显著性",
        note=(
            "把 B0 v1 的每个验证指标减去置换零参照（val 按 event%20 分两半、bootstrap）的均值、"
            "再除以零参照标准差得到 z。offset、width 的中位 z 为 "
            f"{np.median(zo):+.2f}、{np.median(zw):+.2f}（最负 {zo.min():.2f}、{zw.min():.2f}），落在噪声内；"
            "Δf3、Δf5 中位 "
            f"{np.median(z3):+.1f}、{np.median(z5):+.1f}（最负 {z3.min():.1f}、{z5.min():.1f}），"
            "尾部比例系统性偏小。只用 val（event%10==1），未读 test。"
        ),
        status_label="B0 v1 占位基线（非最终）",
    )
    d = f1.load_json(
        "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/H4_b0_val_metrics.json",
        "cell_table[*].{z_offset,z_width,z_d_f3,z_d_f5,zero_*_std}",
    )
    f1.src(
        "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/H2_zero_reference.json",
        "bootstrap.per_cell[*].{offset,width,d_f3,d_f5}.{mean,std}",
        "置换零参照：val 两半（event%20<10 vs ≥10），bootstrap 50 次",
    )

    panels = [
        ("(a) offset", "z_offset"),
        ("(b) width ratio", "z_width"),
        ("(c) $\\Delta f_3$", "z_d_f3"),
        ("(d) $\\Delta f_5$", "z_d_f5"),
    ]
    fig, axes = f1.figure("full", 2, 2)
    for ax, (ttl, key) in zip(axes.flat, panels):
        pts = [
            (float(c[key]), c["label"])
            for c in ct
            if c.get(key) is not None and abs(float(c[key])) < 100.0
        ]
        pts.sort(key=lambda p: p[0])
        z = np.array([p[0] for p in pts], dtype=float)
        x = np.arange(1, z.size + 1)
        ax.axhspan(-2.0, 2.0, facecolor="#e8eef5", edgecolor="none", zorder=0)
        ax.grid(axis="y", color="#ececec", lw=0.6, zorder=0.5)
        ax.axhline(0.0, color="#222222", lw=1.0, zorder=2)
        for s in (-2.0, 2.0):
            ax.axhline(s, color="#9aa0a6", lw=0.9, ls=(0, (4, 3)), zorder=2)
        ax.errorbar(
            x, z, yerr=1.0, fmt="o", ms=3.4, mfc="black", mec="black", mew=0.0,
            ecolor="#8c8c8c", elinewidth=0.75, capsize=0.0, zorder=3,
        )
        ax.set_xlim(0.3, z.size + 0.7)
        ax.set_ylim(min(z.min() - 2.0, -3.2), max(z.max() + 2.0, 3.2))
        ticks = [t for t in (1, 10, 20, 30, 40) if t <= z.size]
        ax.set_xticks(ticks)
        ax.set_title(
            ttl + "\n" + f"$n$ = {z.size}, median $z$ = {np.median(z):+.2f}, min $z$ = {z.min():+.2f}",
            fontsize=12.0,
        )
        if z.size < 40:
            ax.text(
                0.02, 0.97, f"{40 - z.size} cells without a null s.d. omitted",
                transform=ax.transAxes, ha="left", va="top", fontsize=11,
                color="#444444",
            )

    fig.supylabel(
        "$z$ = (model $-$ null mean) / null s.d. (dimensionless)", fontsize=12.5
    )
    fig.supxlabel(
        "D4 cell rank within each panel (1 = most negative $z$); "
        "$n$ = 40/40/40/38 (two $\\Delta f_5$ cells have null s.d. = 0)",
        fontsize=12.0,
    )
    handles = [
        Line2D([], [], marker="o", ls="none", color="black", ms=4.2,
               label="D4 cell ($z$; bar = 1 null s.d.)"),
        Patch(facecolor="#e8eef5", edgecolor="none", label="$|z| \\leq 2$ null band"),
        Line2D([], [], color="#9aa0a6", ls=(0, (4, 3)), lw=1.0, label="$z = \\pm 2$"),
    ]
    axes.flat[0].legend(
        handles=handles, loc="upper left", fontsize=11.0, frameon=True,
        framealpha=0.92, edgecolor="none", handletextpad=0.5, borderpad=0.4,
    )
    f1.save(fig, "9_01_null_reference_z_scores")


# ================================================================== 9_02
def item_9_02() -> None:
    f1.begin(
        "9_02",
        kind="tab",
        title_zh="dxy 选择对 B0 模型侧指标的影响（cut A vs cut B）",
        ppt="第9章 补充：选择口径的模型侧灵敏度",
        note=(
            "H5 的模型侧结果：不要求 pass_dxy 重新训练后，r_k 的 σ68 中位变宽 1.4%（最大 15.5%），"
            "模型−真值的尾部缺失从 −1.3%/−0.5% 增大到 −2.2%/−1.2%。量级远大于 v1→v2 参数漂移（9_05），"
            "说明口径必须固定；数据侧的同一比较见 2_03。"
        ),
    )
    d = f1.load_json(
        "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/H5_cut_sensitivity.json",
        "param_diffs_A_vs_B / val_cut_a.{n_rows,sample_stats_truth,sample_stats_model,compare_cells_summary} / params_cut_{a,b}",
    )
    h4 = f1.load_json("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/H4_b0_val_metrics.json", "d4.compare_cells.summary")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/H4_b0_val_metrics.json", "d4.compare_cells.summary", "cut B 的模型−真值参照")
    pdiff = d["param_diffs_A_vs_B"]
    va = d["val_cut_a"]["compare_cells_summary"]
    cut_a = int(d["params_cut_a"]["cut_n_used"])
    cut_b = int(d["params_cut_b"]["n_used"])
    delta = cut_a - cut_b
    pct = 100.0 * delta / cut_b
    hb = h4["d4"]["compare_cells"]["summary"]

    rows = [
        ["训练行数", _i(cut_a), _i(cut_b), f"{delta:+,}（{pct:+.1f}%）", "cut A 不要求 pass_dxy；cut B 为默认"],
        ["格数 / 合并组", "288 / 24", "288 / 24", "相同", "合并结构未变"],
        ["r_k 中位漂移 |Δmed|", "—", "—", f"中位 {_e(pdiff['r_k']['median_abs_dmed'])}, 最大 {_e(pdiff['r_k']['max_abs_dmed'])}", "cut A 重拟合后的参数差（288 格）"],
        ["r_k σ68 比 A/B", "—", "—", f"中位 {pdiff['r_k']['median_sigma68_ratio_A_over_B']:.4f}（{_rng(pdiff['r_k']['min_sigma68_ratio_A_over_B'], pdiff['r_k']['max_sigma68_ratio_A_over_B'], 3)}）", "最大 15.5% 变宽"],
        ["d_eta 中位漂移", "—", "—", f"中位 {_e(pdiff['d_eta']['median_abs_dmed'])}, 最大 {_e(pdiff['d_eta']['max_abs_dmed'])}", ""],
        ["d_eta σ68 比 A/B", "—", "—", f"中位 {pdiff['d_eta']['median_sigma68_ratio_A_over_B']:.4f}（{_rng(pdiff['d_eta']['min_sigma68_ratio_A_over_B'], pdiff['d_eta']['max_sigma68_ratio_A_over_B'], 3)}）", ""],
        ["d_phi 中位漂移", "—", "—", f"中位 {_e(pdiff['d_phi']['median_abs_dmed'])}, 最大 {_e(pdiff['d_phi']['max_abs_dmed'])}", ""],
        ["d_phi σ68 比 A/B", "—", "—", f"中位 {pdiff['d_phi']['median_sigma68_ratio_A_over_B']:.4f}（{_rng(pdiff['d_phi']['min_sigma68_ratio_A_over_B'], pdiff['d_phi']['max_sigma68_ratio_A_over_B'], 3)}）", ""],
        ["模型−真值 offset 中位", f"{va['offset_median']:+.3e}", f"{hb['offset']['median']:+.3e}", f"{va['offset_median'] - hb['offset']['median']:+.2e}", f"cut A 的 max|offset| = {va['offset_max_abs']:.3f}"],
        ["模型−真值 width 中位", f"{va['width_median']:.5f}", f"{hb['width']['median']:.5f}", f"{100 * (va['width_median'] / hb['width']['median'] - 1):+.2f}%", ""],
        ["模型−真值 Δf3 中位", f"{va['d_f3_median']:+.4f}", f"{hb['d_f3']['median']:+.4f}", f"{va['d_f3_median'] - hb['d_f3']['median']:+.4f}", "cut A 尾部缺失更大"],
        ["模型−真值 Δf5 中位", f"{va['d_f5_median']:+.4f}", f"{hb['d_f5']['median']:+.4f}", f"{va['d_f5_median'] - hb['d_f5']['median']:+.4f}", ""],
        ["KS_mean（r_k / d_eta / d_phi）", "{:.4f} / {:.4f} / {:.4f}".format(va["ks_mean"]["r_k"], va["ks_mean"]["d_eta"], va["ks_mean"]["d_phi"]), "{:.4f} / {:.4f} / {:.4f}".format(hb["ks_mean"]["r_k"], hb["ks_mean"]["d_eta"], hb["ks_mean"]["d_phi"]), "cut A 全部更大", ""],
        ["MMD² 中位", _e(va["mmd2"]["median"]), _e(hb["mmd2"]["median"]), f"{100 * (va['mmd2']['median'] / hb['mmd2']['median'] - 1):+.0f}%", ""],
    ]
    f1.save_table(
        "9_02_model_side_dxy_cut_sensitivity",
        ["量", "cut A（训练/评估均不要求 dxy）", "cut B（默认 pass_dxy == 1）", "差 / 比值", "说明"],
        rows,
        caption=(
            "表 9_02 H5 的模型侧口径灵敏度：cut A 与 cut B 的模型参数及模型−真值指标。cut A 的模型侧漂移约比 v1→v2 参数漂移大一个量级（中位 4.40e-05 对 3.02e-06）；"
            "数据侧同一比较见 2_03。注：truth_cut_a_vs_cut_b 不是模型比较（A 为模型侧、B 为参照），故本表只用模型侧。"
        ),
    )


# ================================================================== 9_03
def item_9_03() -> None:
    f1.begin(
        "9_03",
        kind="tab",
        title_zh="prefix 数据集相对 full 记录的偏差（J5，caliber A）",
        ppt="第9章 补充：prefix 数据集偏差",
        note=(
            "每过程前 2M 事件的 prefix 数据集与 full 记录在 20 个 D4 格上逐项对比：核心中位数偏差 ~1e-3、"
            "σ68 偏差 ~1e-4，但尾部 f3/f5 偏差可达 ~1%。four processes 的 first-2m 行逐位相同，"
            "所以差异纯粹来自样本量——凡是用 prefix 得到的尾部结论都要带 ~1% 的系统量级。"
        ),
    )
    d = f1.load_json(
        "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J5_prefix_vs_full.json",
        "summary.calibers.A.{r_k,d_eta,d_phi}.{med,sigma68,f3,f5} / summary.same_first_2m",
    )
    cal = d["summary"]["calibers"]["A"]
    rows = []
    for var in ("r_k", "d_eta", "d_phi"):
        for stat in ("med", "sigma68", "f3", "f5"):
            e = cal[var][stat]
            rows.append([
                VAR_LABEL[var],
                STAT_LABEL[stat],
                _e(e["abs_diff"]),
                "+" if e["diff"] >= 0 else "−",
                f"cell {e['cell']}（{PROC.get(e['key'], e['key'])}）",
            ])
    same = d["summary"]["same_first_2m"]
    n_same = sum(1 for v in same.values() if v["rows_equal"])
    f1.save_table(
        "9_03_prefix_vs_full_bias",
        ["变量", "统计量", "max |prefix − full|", "符号", "出现格（过程）"],
        rows,
        caption=(
            "表 9_03 prefix（每过程 2M 事件）与 full 记录在 caliber A（全部行）下的最大 |差|，20 个 D4 格 × 12 个统计量；"
            f"四过程 first-2m 行逐位相同（{n_same}/4 rows_equal，max_abs_row_diff = 0），差异只来自样本量；"
            "尾部 f3/f5 差约 1%，中位差 2e-3 量级。"
        ),
    )


# ================================================================== 9_04
def item_9_04() -> None:
    f1.begin(
        "9_04",
        kind="tab",
        title_zh="上游旧 J/ψ anchor 表的复现（U4，20 格）",
        ppt="第9章 补充：上游旧 anchor 的复现",
        note=(
            "用我们的拟合器逐格复现上游旧 J/ψ anchor CSV：19 格可用，最大 |Δμ| 5.4e-4 MeV、最大 |Δσ| 1.2e-6 MeV，"
            "逐格一致到浮点噪声。唯一的病态格 3-4（|η| 1.8–2.4、pT 40–200 GeV）μ 落到 2.61 GeV、σ 落到 0.5 MeV，"
            "复现同样忠实——说明夹具与上游实现一致，病态来自数据本身而非复现误差。"
        ),
    )
    d = f1.load_json(
        "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_old_repro.json",
        "cells.jpsi[*] / upstream_comparison.{jpsi_csv_vs_repro,summary} / regions.jpsi",
    )
    cells = d["cells"]["jpsi"]
    cmp_ = d["upstream_comparison"]["jpsi_csv_vs_repro"]
    rows = []
    for c in cells:
        key = f"{c['ieta']}-{c['ipt']}"
        e = cmp_[key]
        note = "" if c["usable"] else f"病态：χ²/ndf {c['chi2_ndf']:.2f}"
        rows.append([
            _rng(c["abseta"][0], c["abseta"][1], 1),
            _rng(c["apt"][0], c["apt"][1], 0),
            _i(c["n_window"]),
            f"{c['mu']:.7f}",
            _e(e["d_mu_MeV"]),
            f"{c['sigma']:.7f}",
            _e(e["d_sigma_MeV"]),
            "yes" if c["usable"] else "no",
            note,
        ])
    f1.save_table(
        "9_04_old_anchor_reproduction",
        ["|η| 范围", "pT 范围 [GeV]", "N_window", "μ_repro [GeV]", "Δμ [MeV]", "σ_repro [GeV]", "Δσ [MeV]", "usable", "备注"],
        rows,
        caption=(
            "表 9_04 用我们的拟合器复现上游旧 J/ψ anchor 表（20 格；Δ = 复现 − 上游 CSV）。"
            f"最大 |Δμ| = {d['upstream_comparison']['jpsi_csv_max_abs_d_mu_MeV']:.2e} MeV，"
            f"最大 |Δσ| = {d['upstream_comparison']['jpsi_csv_max_abs_d_sigma_MeV']:.2e} MeV，N_window 完全相同。"
            "3-4 格的病态值被忠实复现，说明其来自数据本身。"
        ),
    )


# ================================================================== 9_05
def item_9_05() -> None:
    f1.begin(
        "9_05",
        kind="tab",
        title_zh="B0 参数从 v1 到 v2 的漂移（S3）",
        ppt="第9章 补充：v1→v2 参数漂移",
        note=(
            "v2 只把训练选择改成 B′（dR<0.01 且 pass_dxy），行数少 0.085%；B0 参数漂移中位 1e-6–1e-5、最坏 2.4e-4（r_k），"
            "比 H4 的模型−真值差（1e-2 量级）小两个量级，不会改变任何结论。B0e 分位表的最大 25.45 只出现在边界分位，"
            "是外推伪影（界内最大 0.052），不应引用。"
        ),
    )
    d = f1.load_json(
        "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S3_baselines_v2.json",
        "row_counts / grid / diff_vs_v1.{b0,b0phi,b0e_quantiles}",
    )
    rc = d["row_counts"]
    b0 = d["diff_vs_v1"]["b0"]
    bp = d["diff_vs_v1"]["b0phi"]
    be = d["diff_vs_v1"]["b0e_quantiles"]
    bd = be["boundary_diagnostics"]
    rows = [
        ["训练行数", f"{_i(rc['v1_b0_cut']['n_used'])} → {_i(rc['v2_b0_cut']['n_used'])}（{rc['delta_rows_v2_minus_v1']:+,}）", f"v2 另从 split 移出 {_i(rc['v2_computation']['n_caliber_removed_in_split'])} 行（口径细化）"],
        ["格数 / 合并组", f"288 / 24 → {d['grid']['n_cells']} / {d['grid']['n_merges_v2']}", "合并结构未变；{}/{} 格的参数有变动".format(b0["n_cells_with_changed_med_or_sigma"], b0["n_cells"])],
        ["B0 r_k |Δmed|", f"中位 {_e(b0['med_shift']['r_k']['median_abs'])}, 最大 {_e(b0['med_shift']['r_k']['max_abs'])}", "分位表外推误差量级"],
        ["B0 r_k |Δσ68|", f"中位 {_e(b0['sigma68_shift']['r_k']['median_abs'])}, 最大 {_e(b0['sigma68_shift']['r_k']['max_abs'])}", ""],
        ["B0 d_eta / d_phi |Δmed|", f"{_e(b0['med_shift']['d_eta']['median_abs'])} / {_e(b0['med_shift']['d_phi']['median_abs'])}（最大 {_e(b0['med_shift']['d_eta']['max_abs'])} / {_e(b0['med_shift']['d_phi']['max_abs'])}）", ""],
        ["B0ϕ |Δa| / |Δb|", f"中位 {_e(bp['median_abs']['a'])} / {_e(bp['median_abs']['b'])}（最大 {_e(bp['max_abs']['a'])} / {_e(bp['max_abs']['b'])}）", "a 自身中位 1.68e-3、振幅中位 2.00e-3"],
        ["B0ϕ |Δamplitude| / |Δrms|", f"中位 {_e(bp['median_abs']['amplitude'])} / {_e(bp['median_abs']['rms_residual'])}（最大 {_e(bp['max_abs']['amplitude'])} / {_e(bp['max_abs']['rms_residual'])}）", ""],
        ["B0e 分位 |Δ| 中位", f"{_e(be['median_abs']['all'])}（r_k {_e(be['median_abs']['r_k'])}）", "全分量共享同一分位关系"],
        ["B0e 分位 |Δ| 界内最大", f"{bd['interior_max_abs']:.4f}（r_k）", f"只在 p∈[{bd['interior_probability_range'][0]}, {bd['interior_probability_range'][1]}] 内统计"],
        ["B0e 分位 |Δ| 边界最大", f"{be['max_abs']['r_k']:.2f}（r_k）", "边界分位（p<0.005 或 >0.995）外推伪影，勿引用"],
    ]
    f1.save_table(
        "9_05_v1_to_v2_parameter_drift",
        ["量", "v1 → v2", "说明"],
        rows,
        caption=(
            "表 9_05 S3 的 v1→v2 参数漂移（B0 200 万格参数、B0ϕ 拟合、B0e 分位表）。漂移量级 1e-6–1e-4，"
            "远小于模型−真值差，不会改变任何结论；B0e 的 25.45 是边界分位外推伪影（界内最大 0.052），不应引用。"
        ),
    )


# ================================================================== 9_06
def item_9_06() -> None:
    f1.begin(
        "9_06",
        kind="tab",
        title_zh="B5 早停与 B5 ≡ B0e 的身份判定（S4 + J8）",
        ppt="第9章 补充：B5 早停与 B0e 同一性",
        note=(
            "B5 refine 在 B0e checkpoint 上只训练 2 轮即早停：第一轮 val MMD² 2.28e-6 就高于 B0e 的 2.08e-6，"
            "best_epoch = −1，最终权重逐位等于 B0e（max|Δr| = 0；末层权重为 0）。J8 评估的 4 处差异全为计时，"
            "因此“第一层 B0e 胜出”不能解释为 B5 更差——B5 没有产生任何改变。"
        ),
    )
    s = f1.load_json("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S4_b5_training.json", "data / early_stop / epochs[0] / identity / identity_checks / val_split_stats")
    j8 = f1.load_json("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J8_b5_vs_b0e_val.json", "fields[*] / n_evaluation_differences / differences")
    es = s["early_stop"]
    ep0 = s["epochs"][0]
    ident = s["identity"]
    ic = s["identity_checks"]
    vss = s["data"]["val_split_stats"]
    jf = {e["field"]: e for e in j8["fields"]}
    n_rows = int(jf["n_rows"]["a"])
    c1_f3 = int(jf["C1.exceed_f3"]["a"])
    c1_f5 = int(jf["C1.exceed_f5"]["a"])
    z_med = float(jf["C4.z_median"]["a"])
    z_max = float(jf["C4.z_max"]["a"])
    rows = [
        ["训练行数", _i(s["data"]["train_rows"]), "B′ ∩ D4 train"],
        ["val 行数（B′ ∩ D4）", f"{_i(s['data']['val_rows_used'])}（早停用）/ {_i(vss['n_kept'])}", f"文件 total {_i(vss['n_rows_file_total'])}；B′ {_i(vss['n_split_bprime'])} 减去 D4 外 {_i(vss['n_outside_d4'])} 后 {_i(vss['n_kept'])}"],
        ["epoch 数", f"{es['epochs_run']}（patience {es['patience']}）", f"stopped_epoch = {es['stopped_epoch']}"],
        ["best_epoch", f"{es['best_epoch']}", f"best_val_mmd = {_e(es['best_val_mmd'])}（即 B0e 的 checkpoint）"],
        ["epoch 0 val MMD²", _e(ep0["val_mmd"]), f"高于 B0e 的 {_e(es['best_val_mmd'])}，未产生改进"],
        ["epoch 0 train MMD² / loss", f"{_e(ep0['train_mmd'])} / {_e(ep0['train_loss'])}", ""],
        ["epoch 0 val max|Δr|", f"{ep0['delta_r_max_abs']:.5f}", "第一轮行为（相对 B0e）"],
        ["身份判定", f"is_b0e_identical = {str(ident['is_b0e_identical']).lower()}", f"criterion: {ident['criterion']}"],
        ["身份核验", f"max|Δr| = {ident['max_abs_delta_r_over_val']:.1f}", f"末层权重 max|w| = {ic['checkpoint_mlp_final_layer_weight_max_abs']:.1f}，bias = {ic['checkpoint_mlp_final_layer_bias_max_abs']:.1f}"],
        ["J8 评估差异", f"{j8['n_evaluation_differences']} 处，全为计时", f"n_rows = {_i(n_rows)}；C1 exceed_f3 = {c1_f3}、exceed_f5 = {c1_f5}"],
        ["J8 C4", f"z 中位 {z_med:+.3f}、max {z_max:.3f}", "与 B0e 完全相同"],
        ["结论", "B5 未能改进 B0e", "第一层 B0e 胜出不是“B5 更差”的证据"],
    ]
    f1.save_table(
        "9_06_b5_early_stop_identity",
        ["项", "数值", "说明"],
        rows,
        caption=(
            "表 9_06 S4 的 B5 早停过程与 B5 ≡ B0e 身份判定，附 J8 的逐项对比。注：早停用 val 1,389,043 行（B′ ∩ D4）、"
            "实际取 124,976 行；J8/H4 评估用的 1,401,582 行只要求 dxy，两者口径不同，不是矛盾。"
        ),
    )


# ================================================================== 9_07
def item_9_07() -> None:
    f1.begin(
        "9_07",
        kind="tab",
        title_zh="辐射核往返精度（V5.1，float32 量化）",
        ppt="第9章 补充：辐射核往返精度",
        note=(
            "把核条目重新施加一遍再与存储的 post-radiation μ 比较：1,080 万 μ 里只有 16 个越界（严格 lab 系判据 1e-6），"
            "最大绝对 |Δp| 5.5e-7 GeV，全部由 float32 舍入 + |p_lab|→0 放大造成，apply() 逻辑无错。"
            "这条记录用来说明核本身没有被这些精度问题污染（kernel_unchanged = true）。"
        ),
    )
    d = f1.load_json(
        "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_1_kernel_roundtrip.json",
        "conclusion.{strict_failure_counts,criterion_A_by_state,cause,n_exceptions}",
    )
    con = d["conclusion"]
    sfc = con["strict_failure_counts"]
    cas = con["criterion_A_by_state"]
    total_mu = sum(int(cas[k]["n_muons"]) for k in ("z", "jpsi", "ups1s"))
    total_ev = sum(int(cas[k]["n_events"]) for k in ("z", "jpsi", "ups1s"))
    n_exc = sum(int(sfc[k]["n_over_tol_p"]) + int(sfc[k]["n_over_tol_e"]) for k in ("z", "jpsi", "ups1s"))
    rows = [
        ["Z → μμ", _i(cas["z"]["n_events"]), _i(cas["z"]["n_muons"]), 0, f"{cas['z']['pass_fraction_by_event']:.6f}", f"{cas['z']['max_abs_dp_GeV']:.1f}", f"{cas['z']['max_rel_p_strict']:.1f}"],
        ["J/ψ → μμ", _i(cas["jpsi"]["n_events"]), _i(cas["jpsi"]["n_muons"]), int(sfc["jpsi"]["n_over_tol_p"]), f"{cas['jpsi']['pass_fraction_by_event']:.8f}", _e(cas["jpsi"]["max_abs_dp_GeV"]), _e(cas["jpsi"]["max_rel_p_strict"])],
        ["Υ(1S) → μμ", _i(cas["ups1s"]["n_events"]), _i(cas["ups1s"]["n_muons"]), f"{int(sfc['ups1s']['n_over_tol_p'])} p + {int(sfc['ups1s']['n_over_tol_e'])} e", f"{cas['ups1s']['pass_fraction_by_event']:.8f}", _e(cas["ups1s"]["max_abs_dp_GeV"]), _e(cas["ups1s"]["max_rel_p_strict"])],
        ["合计", _i(total_ev), _i(total_mu), n_exc, "—", "—", "—"],
    ]
    f1.save_table(
        "9_07_kernel_roundtrip_precision",
        ["态", "事件数", "μ 数", "越界 μ（严格判据）", "通过率（按事件）", "max |Δp| [GeV]", "max 相对偏差"],
        rows,
        caption=(
            "表 9_07 核往返精度：严格 lab 系判据（相对动量差 ≤ 1e-6）；16/7,599,938 个 μ 越界，"
            "由 float32 舍入 + |p_lab|→0 的放大造成，绝对 |Δp| ≤ 5.5e-7 GeV（J/ψ 4.1e-8）。"
            "Z 行的核为恒等（p_lab 范围 [0,0]），其 max|Δp| = 0 平凡成立，仅作对照。"
        ),
    )


# ================================================================== 9_08
def item_9_08() -> None:
    f1.begin(
        "9_08",
        kind="tab",
        title_zh="MMD² 对子样本量的依赖（H2）",
        ppt="第9章 补充：MMD² 子样本依赖性",
        note=(
            "同一批格在 n=5,000 与 20,000 下的 MMD² 比值从 0.059 到 3.38，且不随 n 单调——这是有偏估计量的有限样本效应加上"
            "带宽随 n 变化。含义：C2 判定的 MMD² 只在固定子样本量与固定带宽下可比，跨 n 比较会得到假差异。"
        ),
    )
    d = f1.load_json("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/H2_mmd_robustness.json", "cells[*].{cell,label,n_truth,mmd2_5000,mmd2_20000,ratio_20000_over_5000,bandwidth_5000,bandwidth_20000}")
    rows = []
    for c in d["cells"]:
        rows.append([
            c["cell"],
            c["label"],
            _i(c["n_truth"]),
            _e(c["mmd2_5000"]),
            _e(c["mmd2_20000"]),
            f"{c['ratio_20000_over_5000']:.4f}",
            f"{c['bandwidth_5000']:.4f} / {c['bandwidth_20000']:.4f}",
        ])
    f1.save_table(
        "9_08_mmd_subsample_dependence",
        ["格", "标签", "N_truth", "MMD²（n=5,000）", "MMD²（n=20,000）", "比值 20k/5k", "带宽（5k / 20k）"],
        rows,
        caption=(
            "表 9_08 有偏 MMD² 在 n=5,000 与 20,000 下的对比（8 个 D4 格）。比值 0.059–3.38 且不与 n 单调，"
            "说明该统计量只在固定子样本量与固定带宽下可比；3_07 的 C2 判定不能跨 n 比较。"
        ),
    )


# ================================================================== 9_09
def item_9_09() -> None:
    f1.begin(
        "9_09",
        kind="tab",
        title_zh="估计量玩具检验（V4）",
        ppt="第9章 补充：估计量玩具检验",
        note=(
            "玩具 Z（Voigt + 指数本底，σ_true = 1.2）上，高计数（1e5）偏差 7.6%/8.4% 在 10% 阈内，5 seed 离散与 0 一致；"
            "低计数（1e4）Pearson 低估 7.9%、Neyman 低估 20.3%。这给 Upsilon 闭合并宽度的方向性偏差一个可核对的解释，"
            "也说明为何低统计格的结果要慎用。"
        ),
    )
    d = f1.load_json("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V4_estimator.json", "unit_test.{toy,high_count,seed_scatter,low_count}")
    ut = d["unit_test"]
    hc = ut["high_count"]
    ss = ut["seed_scatter"]
    lc = ut["low_count"]
    sig = ut["toy"]["sigma_true"]
    dmu = np.array(ss["dmu_over_sigma"], dtype=float)
    dsg = np.array(ss["dsigma_over_sigma"], dtype=float)
    rows = [
        [f"高计数玩具（N = {_i(ut['toy']['counts_1e5'])}）", "Δμ/σ", f"{hc['dmu_over_sigma']:+.4f}", "0", f"{hc['dmu_over_sigma']:+.4f}", f"|Δ| < {hc['threshold']}，通过"],
        [f"高计数玩具（N = {_i(ut['toy']['counts_1e5'])}）", "Δσ/σ", f"{hc['dsigma_over_sigma']:+.4f}", "0", f"{hc['dsigma_over_sigma']:+.4f}", f"|Δ| < {hc['threshold']}，通过"],
        [f"5 seed 散布（{ss['seeds']}）", "Δσ/σ 均值 ± 离散", f"{ss['mean_dsigma']:+.4f} ± {ss['sd_dsigma']:.4f}", "0", f"{ss['mean_dsigma']:+.4f}", "与 0 一致"],
        [f"5 seed 散布（{ss['seeds']}）", "Δμ/σ 范围", f"{dmu.min():+.4f} … {dmu.max():+.4f}", "0", "—", "无系统偏向"],
        [f"低计数玩具（N = {_i(lc['counts'])}）", "Pearson σ", f"{lc['pearson_sigma']:.4f}", f"{sig}", f"{100 * (lc['pearson_sigma'] / sig - 1):+.1f}%", "低估"],
        [f"低计数玩具（N = {_i(lc['counts'])}）", "Neyman σ", f"{lc['neyman_sigma']:.4f}", f"{sig}", f"{100 * (lc['neyman_sigma'] / sig - 1):+.1f}%", "低估更多"],
    ]
    f1.save_table(
        "9_09_estimator_toy_validation",
        ["检验", "量", "结果", "参照 / 真值", "偏差", "判定"],
        rows,
        caption=(
            "表 9_09 V4 估计量单元测试（玩具 Z：Voigt γ=1.2476 + 指数本底，σ_true = 1.2）。高计数无偏（阈 10%）；"
            "低计数低估宽度（Pearson −7.9%、Neyman −20.3%），可作为 Upsilon 闭合宽度偏差方向性的解释。"
        ),
    )


# ================================================================== 9_10
def item_9_10() -> None:
    f1.begin(
        "9_10",
        kind="tab",
        title_zh="Upsilon(1S) prior 生成器一致性（E5）",
        ppt="第9章 补充：Upsilon prior 一致性",
        note=(
            "新 Upsilon prior（Pythia 8.318 Onia:all(3S1)，340,485 对）与上游旧 dimuon_zprior（17,262 对）在 5 个量上一致："
            "KS 最大 0.0069、p 最小 0.40，质量低于 9.3 GeV 的对两者均为 0。这条证据表明 prior 的生成器版本差异可以忽略，"
            "第 4 章的 prior 系统误差不需要再加这一项。"
        ),
    )
    d = f1.load_json("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E5_ups1s_consistency.json", "rows[*] / new_prior / old_prior / verdict / worst_ks")
    name_map = {
        "pair pT [GeV]": "对 pT [GeV]",
        "pair |y|": "对 |y|",
        "single muon pT [GeV]": "单 μ pT [GeV]",
        "single muon |eta|": "单 μ |η|",
        "dimuon mass [GeV]": "双 μ 质量 [GeV]",
    }
    rows = []
    for r in d["rows"]:
        pcts = r["quantiles_pct"]
        i10, i90 = pcts.index(10), pcts.index(90)
        new_rng = f"{r['new_quantiles'][i10]:.5g}–{r['new_quantiles'][i90]:.5g}"
        old_rng = f"{r['old_quantiles'][i10]:.5g}–{r['old_quantiles'][i90]:.5g}"
        rows.append([
            name_map.get(r["quantity"], r["quantity"]),
            f"{_i(r['n_new'])} / {_i(r['n_old'])}",
            f"{r['median_new']:.6g} / {r['median_old']:.6g}",
            f"{new_rng} / {old_rng}",
            f"{r['ks_statistic']:.4f}",
            f"{r['ks_pvalue']:.3f}",
        ])
    f1.save_table(
        "9_10_ups1s_prior_consistency",
        ["量", "N（新 / 旧）", "中位（新 / 旧）", "10–90% 区间（新 / 旧）", "KS", "p 值"],
        rows,
        caption=(
            "表 9_10 新 Upsilon(1S) prior 与上游 dimuon_zprior 的分布一致性（5 个量）。"
            f"判定：{d['verdict']}，worst KS = {d['worst_ks']:.4f}；质量 < 9.3 GeV 的对两者 fraction 均为 0。"
            "生成器版本（Pythia 8.318 Onia:all(3S1)）与 QED 设置相同，种子不同。"
        ),
    )


# ================================================================== 9_11
def item_9_11() -> None:
    f1.begin(
        "9_11",
        kind="tab",
        title_zh="Upsilon(1S) 闭合在不同 E 链构造下的稳定性（V7）",
        ppt="第9章 补充：Upsilon 闭合的 E 链变体",
        note=(
            "E 链的 6 种构造（N_os、注入本底、窗口变体、单一核）下 Upsilon(1S) 闭合都稳定：|Δμ/μ| ≤ 0.007%、"
            "|Δσ/σ| ≤ 0.71%，全在 0.05%/1.0% 阈值内。唯一超阈的是注入跨事例本底 +1.51%，而那是本底只存在于峰窗内的"
            "程序伪影（拟合区间边缘硬截断），不是物理。状态 T8a-r2 复核中，与 6_02 的估计量对比互补。"
        ),
        status_label="T8a-r2 复核中",
    )
    d = f1.load_json(
        "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure.json",
        "regions.ups1s.{cases,d20_items_1_3,caveats} / flag_criteria",
    )
    cases = d["regions"]["ups1s"]["cases"]
    label = {
        "nos50": "E 链 N_os = 50",
        "nos100": "E 链 N_os = 100",
        "nos200": "E 链 N_os = 200（名义）",
        "ebkg": "E 侧注入跨事例本底",
        "variation": "拟合窗口变体",
        "single": "单一辐射核",
    }
    rows = []
    for key in ("nos50", "nos100", "nos200", "ebkg", "variation", "single"):
        c = cases[key]
        flag = c.get("flag") or {}
        mark = "σ 显著" if flag.get("sigma_significant") else ("μ 显著" if flag.get("mu_significant") else "—")
        rows.append([
            label[key],
            c["n_os"],
            f"{c['mu_O']:.7f} / {c['mu_E']:.7f}",
            f"{c['rel_mu_pct']:+.4f}",
            f"{c['sigma_O']:.7f} / {c['sigma_E']:.7f}",
            f"{c['rel_sigma_pct']:+.4f}",
            f"{c['chi2_ndf_O']:.2f} / {c['chi2_ndf_E']:.2f}（{mark}）",
        ])
    f1.save_table(
        "9_11_ups1s_closure_e_chain_variants",
        ["E 链变体", "N_os", "μ_O / μ_E [GeV]", "Δμ/μ [%]", "σ_O / σ_E [GeV]", "Δσ/σ [%]", "χ²/ndf O / E 与标记"],
        rows,
        caption=(
            "表 9_11 Upsilon(1S) 闭合在 6 种 E 链构造下的结果（名义 N_os = 200；阈 |Δμ/μ| 0.05%、|Δσ/σ| 1.0%）。"
            "只有 ebkg 的 +1.51% 超阈，但注入的跨事例本底只存在于峰窗内（拟合区间边缘硬截断），宽度膨胀由程序伪影主导；"
            "Upsilon 闭合使用 single-CB 估计量。状态 T8a-r2 复核中。"
        ),
    )


# ================================================================== 9_12
def item_9_12() -> None:
    f1.begin(
        "9_12",
        kind="tab",
        title_zh="勘误汇总（E01–E12）",
        ppt="第9章 补充：数字口径勘误",
        note=(
            "汇报用：把本轮图表核对中发现的 12 条数字口径问题集中登记，后续图表、索引与论文一律按本表口径执行。"
            "只登记、不改原文件（R1 只读、R7 不删）；类型（错误／口径／待核）见 docs/errata.md。"
        ),
    )
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/errata.md", "E01–E12 各节（原文件与位置、原写法、正确值或口径、依据、发现任务）")
    headers = ["编号", "原文件与位置", "原写法", "正确值或口径", "依据（文件→字段）", "发现任务"]
    rows = [
        ["E01", "docs/T4b_FSR_REPORT.md §3.2（第 119–129 行）与第 115 行", "n 列混用计数口径：ψ(2S) 全事例 270,770/272,285；双 μ |η|<2.4 92,981/93,862；J/ψ 锚点接受度 575/646", "样本级 ψ(2S) 270,805/285,077；接受度内 ψ(2S) 1,039/1,067、J/ψ 575/648；落入拟合窗后 575/646、1,039/1,044；列名须写明 tier", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json → resonances.psi2s.n_pairs_noFSR=270805、n_pairs_FSR=285077、acceptance.n_acc_noFSR=1039、n_acc_FSR=1067；resonances.jpsi.acceptance.n_acc_FSR=648；resonances.*.pooled.*.n", "FIG1（4_02）"],
        ["E02", "docs/T8a-r_REPORT.md §10 表（第 288–293 行）", "列名「pooled − 上游均值」，实际减的是上游第一档；J/ψ −1.7e-4、ψ(2S) −1.3e-4、Υ(1S) +6.1e-4", "减三档均值（J/ψ 0.981397、ψ(2S) 0.978657、Υ 0.962170）后为 J/ψ +1.4e-4、ψ(2S) −2.6e-4、Υ +2.0e-4；J/ψ 变号；4_08 只用 pooled − mean(upstream)", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/kernel_pooled_p5.json → pooled 0.981536 / 0.978400 / 0.962374；docs/UPSTREAM_dimuon_anchor_round8_2026-11-07.md 第 13 行（三档值）", "FIG1（4_08）"],
        ["E03", "docs/PLAN_v1.6.md §1.2（第 186 行）", "「前向区（1.2≤|η|<2.4）模拟比数据大 3–9 倍」", "RMS 振幅比 MC/数据：正 η 端 8.9–9.1、负 η 端 1.9–2.4、中心 1.0–1.1；两侧不对称，合并区间掩盖了它", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_mc_z.json 逐箱拟合；verify/T4/E1_charge_phi_eta_structure.json → amplitude_by_eta；复算 code/fig1_ch2.py（2_06）", "FIG1（2_06）"],
        ["E04", "docs/T8a-r_REPORT.md 第 15、174 行附近（V5 归因）", "「G2 与 G1 的拟合宽度差 +7.6658%，能解释 C-Z 宽度偏差的 96.3%」", "96.3% = 7.6658/7.96，gen 级分子与 reco 级分母不能相除；E′ 的 +8.283% 因供体质量截断（窗内 E′ 99%、O 92%，χ²/ndf≈430）也不采纳；两种归因均不采纳，等 T8a-r3 恒等起步链", "docs/DECISION_MEMO_T8a-r2_FIG1_2026-11-07.md 第一部分 ⑦ 与汇总行；verify/T8a-r/V5_cz_diagnosis.json → attribution.fsr_effect_on_closure_pp；verify/T8a-r2/W5_z_fsr.json → closure_check.by_cell_set.set7（rel_sigma_E_O_pct 7.410）", "T8a-r2 复核 + FIG1（6_03）"],
        ["E05", "docs/T8a-r2_REPORT.md §5.2（第 176 行及前后）；docs/T8a-r2_STATUS.md 第 30 行", "判据「QED=off 时 ⟨1−x⟩ > 0.005 即可能被辐射两次」被触发，标 double_radiation_suspect=true", "判据不成立：μ 的 FSR 来自 TimeShower:QEDshowerByL（默认 on），关掉时 ⟨1−x⟩=0.018149 属部分子簇射；开 0.018425 对关 0.018149，HadronLevel:QED 只额外贡献约 1.5%，不存在「被辐射两次」", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r2/W5_z_fsr.json → qed_off.mean_1mx=0.01814853195542168、mean_1mx_on=0.018425146939414504、rel_diff≈1.5%；DECISION_MEMO 第一部分 ③", "T8a-r2 复核"],
        ["E06", "FIG1 v1 的 docs/tables/progress_2026-11-07/8_01_fsr_impact_on_upstream_anchor.md（及索引条目）", "第七轮（名义核按 onium p̄T 三档）与第八轮（粒子枪）并列引用，未指明 D50 取法", "D50 规定取第八轮；两轮名义核定义相反，不能混引；8_01 只列第八轮，第七轮如保留须单列并注「按 D50 不采用」", "docs/PLAN_v1.6.md §2 D50；docs/UPSTREAM_dimuon_anchor_round8_2026-11-07.md 第 13 行", "FIG1（8_01）"],
        ["E07", "D:/otus_program_data/otus_fastsim/anchors/anchors_v2_z.csv 第 1 行 e0_p3（ieta=0、ipt=3、p̄T 15–40 GeV）", "usable=True、unusable_reason 为空；μ=88,827.82 MeV（较 M_Z 低 2.59%）、σ=1,636.15 MeV、χ²/ndf=15.63", "线形在 94 GeV 处被 p̄T 格边界截断（hist_z e0_p3 止于 94.72 GeV，>94 GeV 仅 137 对、0.08%）；该格不可用；Z 可用格 6 个：e0_p4、e1_p3、e1_p4、e2_p3、e2_p4、e3_p4", "D:/otus_program_data/otus_fastsim/anchors/anchors_v2_z.csv（e0_p3 行）；work/anchors/data_hist_v2.npz → hist_z / edges_z；docs/T8a-r_REPORT.md §9.4；docs/T8a-r2_REPORT.md W2", "FIG1（5_03、6_01、6_05、7_01、7_03、7_04）"],
        ["E08", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_ups1s_nominal.json（及 nos10 / nos100 变体）→ cases.conia_ups1s_nominal.merged", "merged 给出 mu_O=8.5654 GeV、rel_mu_pct=+10.40%、rel_sigma_pct=+24.37%", "mu_O 应在 9.46 GeV 附近；8.5654 = 9.4603 − 0.8948（参数首值/边界混入），χ²/ndf_O=6.45；该 merged 作废，只用 cells 逐格值或 aggregate 加权", "该文件 cases.conia_ups1s_nominal.merged 与 cells.*.mu_O（逐格 9.45–9.47 GeV）；docs/T8a_REPORT.md 注明 joint 不可辨识", "FIG1（6_02）"],
        ["E09", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_charge_phi_eta_structure.json → z_bin_by_bin_data_minus_mc.dmm_mc", "4 个 η 组的 dmm_mc 逐箱完全相同（等于 1.2<|η|<2.4 组），与 amplitude_by_eta 的 η 依赖矛盾", "该列不可用；2_06 改用 verify/T4/E1_fit_mc_z.json 的逐箱拟合值；本列核查归 T8a-r3 Y8；G1（D19）结论依据整体结构判断，不改变，仅标注待核", "同文件 z_bin_by_bin_data_minus_mc 四组数组逐元素相等；amplitude_by_eta", "FIG1（2_06）；DECISION_MEMO 第二部分 7a"],
        ["E10", "FIG1 v1 的 3_01_truth_residual_examples 及索引说明", "直方图 B0 分量用 v1 高斯参数（T6 缓存），同图底部 S6 数字来自 v2", "统一到 repo/artifacts/b0_gauss_params_v2.json（params_version v2、口径 B′、git_commit e7ce84f72a23）；3_01 重画并注明参数文件、版本、抽样种子", "上述 JSON 的 params_version / caliber / cut；verify/T7b/S6_baselines_val.json", "FIG1；DECISION_MEMO 第二部分 4e"],
        ["E11", "FIG1 v1 的 6_01（7 格，丢 cell 18）、7_01／7_03／7_04（8 格）、5_03（含 e0_p3）", "同一物理量在不同图上用了不同的格集合", "统一 6 个可用格（去 e0_p3、e3_p3）；closure 点只能给 6 格口径（V7 无 6 格重拟合，用 W5 set6 并注明链口径）", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r2/W5_z_fsr.json → cell_sets.set6；DECISION_MEMO 第二部分 2a、6c", "FIG1"],
        ["E12", "FIG1 v1 的 7_03_fsr_width_effect", "纵轴「Δσ_FSR/σ_noFSR [%]」，Z 六格 9.6–22.1%", "统一为「(预测_有FSR − 预测_无FSR)/σ_data」，单位百分点；Z 六格约 8.9–20.5 个百分点（σ_data ≈ σ_noFSR/1.0774）", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V8_uncorrected.json → 逐格 rel_sigma_fsr 与 rel_sigma_nofsr；DECISION_MEMO 第二部分 2b", "FIG1"],
    ]
    f1.save_table(
        "9_12_errata_summary",
        headers,
        rows,
        caption="表 9_12 勘误汇总（E01–E12）。详见 docs/errata.md；本表为汇报用摘要。",
    )


# ================================================================== main
def main() -> None:
    f1.guard("8_01", item_8_01,
             title_zh="FSR 对上游 dimuon_anchor 结论的影响（按 D50 取第八轮）",
             ppt="第8章 上游 dimuon_anchor 的相关结论", kind="tab")
    f1.guard("9_01", item_9_01,
             title_zh="B0 指标相对置换零参照的 z 分数",
             ppt="第9章 补充：B0 占位基线的统计显著性", kind="fig")
    f1.guard("9_02", item_9_02, title_zh="dxy 选择对 B0 模型侧指标的影响", ppt="第9章 补充：选择口径的模型侧灵敏度", kind="tab")
    f1.guard("9_03", item_9_03, title_zh="prefix 数据集相对 full 记录的偏差", ppt="第9章 补充：prefix 数据集偏差", kind="tab")
    f1.guard("9_04", item_9_04, title_zh="上游旧 J/ψ anchor 表的复现", ppt="第9章 补充：上游旧 anchor 的复现", kind="tab")
    f1.guard("9_05", item_9_05, title_zh="B0 参数从 v1 到 v2 的漂移", ppt="第9章 补充：v1→v2 参数漂移", kind="tab")
    f1.guard("9_06", item_9_06, title_zh="B5 早停与 B5 ≡ B0e 的身份判定", ppt="第9章 补充：B5 早停与 B0e 同一性", kind="tab")
    f1.guard("9_07", item_9_07, title_zh="辐射核往返精度", ppt="第9章 补充：辐射核往返精度", kind="tab")
    f1.guard("9_08", item_9_08, title_zh="MMD² 对子样本量的依赖", ppt="第9章 补充：MMD² 子样本依赖性", kind="tab")
    f1.guard("9_09", item_9_09, title_zh="估计量玩具检验", ppt="第9章 补充：估计量玩具检验", kind="tab")
    f1.guard("9_10", item_9_10, title_zh="Upsilon(1S) prior 生成器一致性", ppt="第9章 补充：Upsilon prior 一致性", kind="tab")
    f1.guard("9_11", item_9_11, title_zh="Upsilon(1S) 闭合在不同 E 链构造下的稳定性", ppt="第9章 补充：Upsilon 闭合的 E 链变体", kind="tab")
    f1.guard("9_12", item_9_12, title_zh="勘误汇总（E01–E12）", ppt="第9章 补充：数字口径勘误", kind="tab")
    print("DONE fig1_ch9: 13 items")


if __name__ == "__main__":
    main()
