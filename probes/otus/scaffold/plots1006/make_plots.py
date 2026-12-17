"""Explanatory figures for the 2026-10-06 status report.

Generates eight PNGs under scaffold/plots1006/ that visualise, for a reader who
does not follow the training project:

  01  what works / what fails (summary scorecard)
  02  why it fails: the marginal-identifiability counterexample (synthetic)
  03  the variance budget on real numbers (law of total variance)
  04  the dead noise channel (learned vs required resolution)
  05  the five refuted mechanisms and their pre-declared criteria
  06  the OOD width failure as a pair-pT extrapolation artefact (I6 artifact)
  07  kernel calibration: one law hits both regions, the estimator does not
  08  where we are and what decides the next step (decision tree)

Numbers are artifact-measured values quoted from `memory.md`,
`docs/project_tree.md` v2 and `docs/dimuon_response_delphes_decision_2026-10-06.md`
(2026-10-06 snapshot); figure 06 reads the retained artifact
`outputs/cms_Joint/upsilon_map_spread/upsilon_map_spread.json` directly.
Labels follow CLAUDE.md section 2.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent

OK = "#2b7a4b"       # green: works
BAD = "#b3352f"      # red: fails
NEUTRAL = "#4a6fa5"  # blue
GREY = "#8d8d8d"
ORANGE = "#cf7a1f"

plt.rcParams.update(
    {
        "font.family": ["Microsoft YaHei", "DejaVu Sans"],
        "font.size": 10,
        "axes.unicode_minus": False,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "figure.dpi": 160,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": ":",
    }
)

# --------------------------------------------------------------------------
# artifact-measured inputs (2026-10-06 snapshot)
# --------------------------------------------------------------------------

# Upsilon positions: A2frozen stage-3 best, continuum-reweighted prior
UPS_POS = {"1S": 20.5, "2S": 4.1, "3S": 6.0}          # MeV, memory.md F4 table
UPS_POS_DRIFT = 1.5                                    # 1-3 MeV best-to-last
# Upsilon widths: D3b native multipliers
UPS_WIDTH = {"1S": 236.0, "2S": 278.0, "3S": 290.0}    # MeV
UPS_REF, UPS_REF_ERR = 84.416, 3.118                   # our own fit, not CMS-official
LIT_ALL_ETA, LIT_INNER = (96.0, 2.0), (69.0, 2.0)      # CMS 1012.5545

# per-event inversion (ppzee paired bench)
PER_EVENT = {
    "upstream OTUS": 3.3304,
    "identity": 1.0000,
    "ours (stage 2)": 0.9843,
    "ours (stage 1)": 0.9808,
    "oracle": 0.8099,
}
COV68, COV68_NULL = 0.0565, 0.6387
COV95, COV95_NULL = 0.1034, 0.8988
PULL, PULL_NULL = 20.40, 1.0499

# variance budget, MeV
DATA_STD, PRIOR_STD = 28.03, 14.93
TARGETS = {"std E\n(adopted 23.81)": 23.81, "robust F\n(30.02)": 30.02, "kernel fit\n(28.1)": 28.1}
MAP_SPREAD = {"A2frozen": 19.1, "A2floor": 15.1, "D3b": 17.6, "Run_H_SR": 11.7}
KERNEL_ONLY_D3B = 34.1
KERNEL_IMPLIED = 33.97                                  # shipped kernel at J/psi

# dead noise channel, Run H audit
TAIL_INIT, TAIL_FINAL = 8.1e-4, 1.75e-4                 # in log-pT units
CORE_FLOOR = 1e-3
UPS_1S_DECODED_STD = 282.0                              # MeV at native noise
NOISE_MOVES = 15.0                                      # MeV of the 282 carried by noise

# kernel calibration, knee 20 GeV (Session 80 fits)
KERNEL_RATIO = {
    "std E": {"J/psi": 1.022, "Z": 1.017},
    "std A": {"J/psi": 1.021, "Z": 1.005},
    "robust F": {"J/psi": 1.021, "Z": 1.008},
}
UPS_PRED = {"std E": 0.744, "std A": 0.886}
KERNEL_STD, KERNEL_ROBUST = 33.2, 29.9
KERNEL_STD_SHIPPED, KERNEL_ROBUST_SHIPPED = 34.87, 30.64
DATA_STD_JPSI, DATA_ROBUST_JPSI = 28.03, 29.97

# kinematics: median muon pT per region
MEDIAN_MUON_PT = {"J/psi": 13.14, "Z": 40.96, "Upsilon(1S)": 4.67}

# refuted mechanisms: (name, pre-declared criterion, measured, verdict)
REFUTED = [
    (
        "学习噪声幅度\n(A2floor, 无 score)",
        "mean-map spread 应上升/被约束",
        "29.1 → 32.8 → 33.0 → 15.1 MeV\n自动收缩到 15.1",
        "FAIL",
    ),
    (
        "cycle 与噪声解耦\n(A2.4)",
        "通道恢复，宽度由噪声承载",
        "native 宽度仍 39.8–40.8 MeV\n选择分数无改善",
        "FAIL",
    ),
    (
        "加重 per-event 权重\n(β×5, A2cycW5native)",
        "强制噪声承担分辨率",
        "宽度与条件闭合不变",
        "FAIL",
    ),
    (
        "z-space cycle\n(D3)",
        "latent mass KS < 0.898 (identity)",
        "最小 0.972，从未低于基准",
        "FAIL",
    ),
    (
        "严格 proper scoring rule\n(Run_H_SR)",
        "5 条预声明判据全过",
        "4/5 失败；score 钉在 91.5\n（所有 8 个坐标被 floor 截断）",
        "FAIL",
    ),
]


def _save(fig, name: str) -> None:
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    print(f"[ok] {path.relative_to(ROOT)}")


# --------------------------------------------------------------------------
# 01 what works / what fails
# --------------------------------------------------------------------------
def fig01_summary() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.4))
    fig.suptitle(
        "OTUS 现状一览（2026-10-06）：什么成功了，什么行不通\n"
        "全部数字 artifact-measured；见 memory.md 与 docs/project_tree.md v2",
        fontsize=12.5,
        fontweight="bold",
    )

    # (a) positions transfer
    ax = axes[0, 0]
    states = list(UPS_POS)
    vals = [UPS_POS[s] for s in states]
    errs = [UPS_POS_DRIFT] * len(states)
    ax.bar(states, vals, yerr=errs, color=OK, alpha=0.85, capsize=5, width=0.55)
    ax.axhline(0, color="k", lw=1)
    ax.axhspan(-30, 30, color=OK, alpha=0.10)
    ax.set_ylim(-45, 45)
    ax.set_ylabel("Υ 峰位 − CMS 拟合 [MeV]")
    ax.set_title("成功①：位置能零样本转移\nA2frozen stage-3 best，±30 MeV 带内", color=OK)
    for x, v in zip(states, vals):
        ax.text(x, v + 4, f"{v:+.1f}", ha="center", fontsize=10, fontweight="bold")
    ax.text(
        0.02, 0.94,
        "模型从未见过 Υ（质量盲）",
        transform=ax.transAxes, fontsize=8.5, color=GREY, va="top",
    )

    # (b) widths fail
    ax = axes[0, 1]
    x = np.arange(len(UPS_WIDTH))
    ax.bar(x, [UPS_WIDTH[s] for s in UPS_WIDTH], color=BAD, alpha=0.85, width=0.55,
           label="解码宽度（native）")
    ax.axhline(UPS_REF, color="k", lw=1.6, label=f"自有拟合 {UPS_REF:.1f} MeV")
    ax.axhspan(UPS_REF - UPS_REF_ERR, UPS_REF + UPS_REF_ERR, color="k", alpha=0.15)
    ax.axhline(LIT_ALL_ETA[0], color=NEUTRAL, ls="--", lw=1.2,
               label=f"CMS {LIT_ALL_ETA[0]:.0f}±{LIT_ALL_ETA[1]:.0f} MeV (全 η)")
    ax.set_xticks(x, list(UPS_WIDTH))
    ax.set_ylabel("Υ 解码宽度 [MeV]")
    ax.set_ylim(0, 330)
    ax.set_title("失败①：宽度差 2.8–3.4 倍\n且失败已定位到 mean map", color=BAD)
    ax.legend(fontsize=7.5, loc="lower right")

    # (c) per-event inversion
    ax = axes[1, 0]
    names = list(PER_EVENT)
    vals = [PER_EVENT[n] for n in names]
    colors = [BAD if n == "upstream OTUS" else (OK if n == "oracle" else NEUTRAL) for n in names]
    colors = [GREY if n == "identity" else c for n, c in zip(names, colors)]
    ax.barh(names, vals, color=colors, alpha=0.85)
    ax.axvline(1.0, color="k", lw=1.4, ls="--")
    ax.text(1.02, -0.42, "identity = 没做事", fontsize=8, color="k")
    ax.set_xlabel(r"residual_rms_vs_identity（越低越好）")
    ax.set_xlim(0, 3.6)
    ax.set_title("失败②：逐事例反演≈恒等映射\n(0.984 vs 1.000；oracle 0.810)", color=BAD)
    for i, v in enumerate(vals):
        ax.text(v + 0.05, i, f"{v:.3f}", va="center", fontsize=8.5)

    # (d) calibration
    ax = axes[1, 1]
    groups = ["68% 覆盖", "95% 覆盖"]
    ours = [COV68, COV95]
    null = [COV68_NULL, COV95_NULL]
    x = np.arange(len(groups))
    w = 0.36
    ax.bar(x - w / 2, ours, w, color=BAD, alpha=0.85, label="我们的 encoder")
    ax.bar(x + w / 2, null, w, color=GREY, alpha=0.85, label="有限抽样校准 null")
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("覆盖率")
    ax.set_title("失败③：后验过窄（居中但不可信）\npull 20.40 vs null 1.05", color=BAD)
    ax.legend(fontsize=8)
    for xi, (a, b) in enumerate(zip(ours, null)):
        ax.text(xi - w / 2, a + 0.02, f"{a:.3f}", ha="center", fontsize=8.5)
        ax.text(xi + w / 2, b + 0.02, f"{b:.3f}", ha="center", fontsize=8.5)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, "01_summary_scorecard.png")


# --------------------------------------------------------------------------
# 02 identifiability counterexample
# --------------------------------------------------------------------------
def fig02_counterexample() -> None:
    rng = np.random.default_rng(7)
    V = 1.0
    n = 200_000
    z = rng.normal(0.0, 1.0, n)
    eps = rng.normal(0.0, 1.0, n)
    arms = [(1.0, "a = 1.0  （分辨率全在均值图）", NEUTRAL),
            (0.6, "a = 0.6", OK),
            (0.0, "a = 0.0  （分辨率全在噪声）", ORANGE)]

    fig = plt.figure(figsize=(12.5, 4.6))
    fig.suptitle(
        "为什么行不通：同一个边际，两种物理\n"
        r"$x = a\,z + \sqrt{V-a^2}\,\varepsilon$，$z\sim N(0,1)$，$\varepsilon\sim N(0,1)$，"
        r"$V=1$ —— 任何 $|a|\leq\sqrt{V}$ 给出完全相同的 $N(0,V)$ 边际",
        fontsize=12, fontweight="bold",
    )

    # (a) identical marginal
    ax = fig.add_subplot(1, 3, 1)
    xs = np.linspace(-4, 4, 400)
    pdf = np.exp(-xs**2 / (2 * V)) / np.sqrt(2 * np.pi * V)
    for a, label, color in arms:
        x = a * z[:40_000] + np.sqrt(V - a**2) * eps[:40_000]
        ax.hist(x, bins=90, density=True, histtype="step", lw=1.6, color=color,
                label=label.split("（")[0])
    ax.plot(xs, pdf, "k--", lw=2.0, label="N(0,V) 解析")
    ax.set_xlabel("x")
    ax.set_ylabel("p(x)")
    ax.set_title("① 三条曲线完全重合\n边际看不出任何区别")
    ax.legend(fontsize=7.5)

    # (b) conditional split
    ax = fig.add_subplot(1, 3, 2)
    zg = np.linspace(-2, 2, 9)
    for a, label, color in arms:
        s = np.sqrt(V - a**2)
        ax.errorbar(zg, a * zg, yerr=s, color=color, lw=2, capsize=4,
                    fmt="o", ms=3.5, label=label)
    ax.set_xlabel("z")
    ax.set_ylabel(r"$E[x|z] \pm \sigma$")
    ax.set_title("② 条件结构完全不同\n均值斜率与噪声宽度在互换")
    ax.legend(fontsize=7.5, loc="upper left")

    # (c) stacked variance budget
    ax = fig.add_subplot(1, 3, 3)
    xpos = np.arange(len(arms))
    mean_part = np.array([a**2 for a, _, _ in arms])
    noise_part = np.array([V - a**2 for a, _, _ in arms])
    ax.bar(xpos, mean_part, 0.5, color=NEUTRAL, alpha=0.9, label=r"Var(M(z)) 均值图")
    ax.bar(xpos, noise_part, 0.5, bottom=mean_part, color=ORANGE, alpha=0.9,
           label=r"E[$\sigma^2$] 噪声")
    ax.axhline(V, color="k", ls="--", lw=1.6)
    ax.text(2.35, V + 0.04, "总量恒定 = Var(x)", ha="right", fontsize=8.5)
    ax.set_xticks(xpos, ["a=1.0", "a=0.6", "a=0.0"])
    ax.set_ylabel("方差")
    ax.set_ylim(0, 1.35)
    ax.set_title("③ 只守恒总量\n分裂完全自由（不可识别）")
    ax.legend(fontsize=8, loc="upper center")

    fig.tight_layout(rect=(0, 0, 1, 0.88))
    _save(fig, "02_identifiability_counterexample.png")


# --------------------------------------------------------------------------
# 03 real variance budget
# --------------------------------------------------------------------------
def fig03_variance_budget() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    fig.suptitle(
        "全方差守恒：Var(x) = Var(M(z)) + E[σ²(z)]　（真实数字，MeV）\n"
        "数据给出总量；先验给出 Var(z)；两项如何分——数据不说",
        fontsize=12, fontweight="bold",
    )

    # (a) quadrature composition at the D3b checkpoint
    ax = axes[0]
    quad = float(np.hypot(17.6, KERNEL_ONLY_D3B))
    labels = ["CMS 数据\n(28.03)", "先验\n(14.93)", "D3b 均值图\n(17.6)",
              "D3b 核\n(34.1)", f"平方和\n({quad:.1f})"]
    vals = [DATA_STD, PRIOR_STD, 17.6, KERNEL_ONLY_D3B, quad]
    colors = [GREY, GREY, NEUTRAL, ORANGE, BAD]
    ax.bar(labels, vals, color=colors, alpha=0.88)
    ax.axhline(DATA_STD, color="k", ls="--", lw=1.5)
    ax.set_ylabel("宽度 [MeV]")
    ax.set_ylim(0, 47)
    ax.set_title(f"① 两个通道平方和 = {quad:.1f} MeV ≈ {quad / DATA_STD:.2f}× 数据\n"
                 "（D3b 实测 native 38.9 MeV = 1.39×；超出部分是核）", color=BAD)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.9, f"{v:.1f}", ha="center", fontsize=8.5)
    ax.tick_params(axis="x", labelsize=7.5)

    # (b) variance budget target^2 - kernel^2
    ax = axes[1]
    names = list(TARGETS)
    targets = np.array([TARGETS[n] for n in names])
    budget = targets**2 - KERNEL_IMPLIED**2
    ax.bar(names, budget, color=BAD, alpha=0.88)
    ax.axhline(0, color="k", lw=1.4)
    ax.set_ylabel(r"预算 $target^2 - kernel^2$  [MeV²]")
    ax.set_title("② 三种目标读数下预算全为负\n核已经用超了，均值图无份额可分", color=BAD)
    for i, b in enumerate(budget):
        ax.text(i, b + 35, f"{b:.0f}", ha="center", fontsize=9.5,
                fontweight="bold", color="white")
    ax.tick_params(axis="x", labelsize=8)
    ax.text(
        0.5, -0.33,
        "核外供 33.97 MeV = 1.43× 采用目标 23.81 MeV",
        transform=ax.transAxes, ha="center", fontsize=8.5, color=GREY,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.87))
    _save(fig, "03_variance_budget.png")


# --------------------------------------------------------------------------
# 04 dead noise channel
# --------------------------------------------------------------------------
def fig04_noise_channel() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    fig.suptitle(
        "噪声通道是死的：分辨率不在噪声里，全在均值图里\n"
        "（Run H 审计，forward hooks，40 万事例）",
        fontsize=12, fontweight="bold",
    )

    # (a) where the Upsilon(1S) width lives
    ax = axes[0]
    labels = ["解码 1S 宽度\n(零噪声)", "其中噪声贡献", "CMS 参考\n(84.4 MeV)"]
    vals = [UPS_1S_DECODED_STD, NOISE_MOVES, UPS_REF]
    colors = [NEUTRAL, BAD, GREY]
    ax.bar(labels, vals, color=colors, alpha=0.88)
    ax.set_ylabel("1S 宽度 [MeV]")
    ax.set_ylim(0, 320)
    ax.set_title("① 282 MeV 里只有 ~15 MeV 来自噪声通道\n84 MeV 的分辨率没被学出来", color=BAD)
    for i, v in enumerate(vals):
        ax.text(i, v + 8, f"{v:.0f}", ha="center", fontsize=9.5, fontweight="bold")
    ax.text(0.97, 0.62,
            "把噪声关掉，1S 宽度几乎不变\n→ 宽度烤进了确定性均值图",
            transform=ax.transAxes, fontsize=8.5, color=GREY, ha="right")

    # (b) learned amplitude collapse
    ax = axes[1]
    stages = ["初始化", "Run H 结束", "物理核要求\n(J/psi 运动学)"]
    core = [6.0e-3, CORE_FLOOR, 8.0e-3]      # core log-pT sigma (floor 1e-3)
    tail = [TAIL_INIT, TAIL_FINAL, np.nan]
    x = np.arange(len(stages))
    w = 0.36
    ax.bar(x - w / 2, core, w, color=NEUTRAL, alpha=0.9, label=r"core $\sigma$ (log pT)")
    tail_plot = [v if np.isfinite(v) else 0 for v in tail]
    ax.bar(x + w / 2, tail_plot, w, color=ORANGE, alpha=0.9, label=r"tail $\sigma$ (log pT)")
    ax.axhline(CORE_FLOOR, color="k", ls=":", lw=1.2)
    ax.text(0.02, CORE_FLOOR * 1.2, "core 地板 1e-3", fontsize=8,
            transform=ax.get_yaxis_transform(), color="k")
    ax.set_yscale("log")
    ax.set_ylim(5e-5, 3e-2)
    ax.set_xticks(x, stages)
    ax.set_ylabel(r"学习到的幅度（log-pT 单位）")
    ax.set_title("② 学到的幅度一路塌到地板\ntail: 8.1e-4 → 1.75e-4（降 4.6 倍）", color=BAD)
    ax.legend(fontsize=8)
    for xi, v in zip(x - w / 2, core):
        ax.text(xi, v * 1.25, f"{v:.1e}", ha="center", fontsize=7.5)
    ax.text(0 + w / 2, TAIL_INIT * 1.3, "8.1e-4", ha="center", fontsize=7.5)
    ax.text(1 + w / 2, TAIL_FINAL * 1.3, "1.75e-4", ha="center", fontsize=7.5)

    fig.tight_layout(rect=(0, 0, 1, 0.86))
    _save(fig, "04_noise_channel_dead.png")


# --------------------------------------------------------------------------
# 05 refuted mechanisms
# --------------------------------------------------------------------------
def fig05_refuted() -> None:
    fig, ax = plt.subplots(figsize=(12.6, 4.6))
    ax.axis("off")
    fig.suptitle(
        "五个机制，同一个失败：它们都在试图让「不可识别的分裂」变得可识别\n"
        "（每个都有 pre-declared 判据，因此每个都是可证伪的否定结果）",
        fontsize=12, fontweight="bold",
    )
    col_labels = ["机制", "预声明判据", "实测", "结论"]
    rows = [[name, crit, meas, verdict] for name, crit, meas, verdict in REFUTED]
    table = ax.table(cellText=rows, colLabels=col_labels, loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(8.6)
    table.scale(1, 2.5)
    widths = [0.20, 0.26, 0.36, 0.10]
    for (r, c), cell in table.get_celld().items():
        cell.set_width(widths[c])
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_facecolor("#2f3b52")
            cell.set_text_props(color="white", fontweight="bold")
        elif c == 3:
            cell.set_facecolor("#f6d5d2")
            cell.set_text_props(color=BAD, fontweight="bold", ha="center")
        elif r % 2 == 0:
            cell.set_facecolor("#f7f7f7")
    ax.text(
        0.5, 0.02,
        "共同原因（I3）：无配对边际目标在保边际重混合 T 下不变 —— "
        r"$(M,\,p_\varepsilon)\to(M\circ T,\,p_\varepsilon\circ T)$，$T_\#\sigma=\sigma$",
        transform=ax.transAxes, ha="center", fontsize=9.5, color=NEUTRAL,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.90))
    _save(fig, "05_refuted_mechanisms.png")


# --------------------------------------------------------------------------
# 06 OOD width as a pair-pT extrapolation artefact (real artifact)
# --------------------------------------------------------------------------
def fig06_ood_pt() -> None:
    path = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/upsilon_map_spread/upsilon_map_spread.json"
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)

    state = payload["states"]["upsilon1s"]
    bins = state["pt_bins"]
    centers = [0.5 * (b["pair_pt_low_gev"] + b["pair_pt_high_gev"]) for b in bins]
    stds = [b["residual_std_mev"] for b in bins]
    means = [b["residual_mean_mev"] for b in bins]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    fig.suptitle(
        "OOD 宽度失败是 pair-pT 外推伪影（I6，真实 artifact）\n"
        f"checkpoint: {Path(payload['checkpoint']).name}，零噪声，1S {state['sampled']:,} 事例 / "
        f"{len(bins)} 个 pair-pT 分位",
        fontsize=12, fontweight="bold",
    )

    ax = axes[0]
    ax.plot(centers, stds, "o-", color=BAD, lw=2, ms=6)
    ax.set_xscale("log")
    ax.set_xlabel("pair-pT [GeV]")
    ax.set_ylabel("残差 std [MeV]")
    ax.set_title("① 低 pT 很健康，高 pT 崩掉")
    for xi, yi in zip(centers, stds):
        ax.annotate(f"{yi:.0f}", (xi, yi), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8)
    ax.set_ylim(0, max(stds) * 1.25)

    ax = axes[1]
    ax.plot(centers, means, "s-", color=NEUTRAL, lw=2, ms=6)
    ax.axhline(0, color="k", lw=1.2, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("pair-pT [GeV]")
    ax.set_ylabel("残差均值 [MeV]")
    ax.set_title("② 偏置在 ~4 GeV 处变号\n(+89 → −159 MeV)")
    for xi, yi in zip(centers, means):
        ax.annotate(f"{yi:+.0f}", (xi, yi), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8)

    ax = axes[2]
    names = list(MEDIAN_MUON_PT)
    pts = [MEDIAN_MUON_PT[n] for n in names]
    colors = [OK, OK, BAD]
    ax.scatter(pts, [0, 0, 0], s=180, color=colors, zorder=3)
    ax.set_xscale("log")
    ax.set_yticks([])
    ax.set_ylim(-1, 1)
    ax.set_xlabel("该区中位缪子 pT [GeV]")
    for xi, n in zip(pts, names):
        ax.annotate(n, (xi, 0), textcoords="offset points", xytext=(0, 16),
                    ha="center", fontsize=9.5, fontweight="bold")
    ax.axvspan(11, 45, color=OK, alpha=0.10)
    ax.text(22, -0.55, "训练区间\n(J/psi, Z)", ha="center", fontsize=8.5, color=OK)
    ax.annotate("", xy=(4.67, -0.25), xytext=(11, -0.25),
                arrowprops=dict(arrowstyle="->", color=BAD, lw=1.8))
    ax.text(6.2, -0.42, "模型必须向下外推", fontsize=8.5, color=BAD, ha="center")
    ax.set_title("③ 为什么必然外推：Υ 在训练区之外")

    fig.tight_layout(rect=(0, 0, 1, 0.87))
    _save(fig, "06_ood_pt_extrapolation.png")


# --------------------------------------------------------------------------
# 07 kernel calibration
# --------------------------------------------------------------------------
def fig07_kernel() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    fig.suptitle(
        "核标定：一条 pT 定律同时命中两个训练区（成功），但估计量口径没对齐（部分失败）",
        fontsize=12, fontweight="bold",
    )

    ax = axes[0]
    x = np.arange(len(KERNEL_RATIO))
    w = 0.34
    ax.bar(x - w / 2, [KERNEL_RATIO[k]["J/psi"] for k in KERNEL_RATIO], w,
           color=OK, alpha=0.9, label="J/psi")
    ax.bar(x + w / 2, [KERNEL_RATIO[k]["Z"] for k in KERNEL_RATIO], w,
           color=NEUTRAL, alpha=0.9, label="Z")
    ax.axhline(1.0, color="k", lw=1.5)
    ax.axhspan(0.95, 1.05, color="k", alpha=0.08)
    for i, k in enumerate(KERNEL_RATIO):
        for off, key in ((-w / 2, "J/psi"), (w / 2, "Z")):
            v = KERNEL_RATIO[k][key]
            ax.text(i + off, v + 0.004, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, list(KERNEL_RATIO))
    ax.set_ylim(0.94, 1.05)
    ax.set_ylabel("拟合 / 目标")
    ax.set_title("① knee 20 GeV：两区同时命中\n(J/psi 与 Z 都在 1.00±0.02)")
    ax.legend(fontsize=8, ncol=2)

    # (b) estimator mismatch
    ax = axes[1]
    labels = ["核 std", "核 robust", "数据 std", "数据 robust"]
    vals = [KERNEL_STD, KERNEL_ROBUST, DATA_STD_JPSI, DATA_ROBUST_JPSI]
    colors = [BAD, BAD, NEUTRAL, NEUTRAL]
    ax.bar(labels, vals, color=colors, alpha=0.88)
    ax.set_ylabel("J/psi 宽度 [MeV]")
    ax.set_ylim(0, 48)
    ax.set_title("② 核的 std > robust，数据的 std < robust\n"
                 "⇒ 按 robust 标定，std 会高 ~19%", color=BAD)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.9, f"{v:.1f}", ha="center", fontsize=9)
    ax.text(0.98, 0.97,
            f"shipped kernel: std {KERNEL_STD_SHIPPED:.1f} / robust {KERNEL_ROBUST_SHIPPED:.1f}\n"
            f"Upsilon(1S) 预测（未见区）: std E {UPS_PRED['std E']:.3f}× / std A {UPS_PRED['std A']:.3f}×",
            transform=ax.transAxes, fontsize=8.2, color=GREY, va="top", ha="right")
    ax.tick_params(axis="x", labelsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.88))
    _save(fig, "07_kernel_calibration.png")


# --------------------------------------------------------------------------
# 08 decision tree / what is next
# --------------------------------------------------------------------------
def _box(ax, x, y, w, h, text, color, fontsize=8.6, textcolor="black", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012",
                                linewidth=1.3, edgecolor=color, facecolor=color + "1f"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
            color=textcolor, fontweight="bold" if bold else "normal", wrap=True)


def fig08_decision_tree() -> None:
    fig, ax = plt.subplots(figsize=(12.6, 6.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.suptitle(
        "现在在跑什么、什么决定下一步（2026-10-06）",
        fontsize=12.5, fontweight="bold",
    )

    _box(ax, 0.02, 0.80, 0.30, 0.13,
         "HPC3 四臂网格（唯一在跑）\n"
         "kneeStd / kneeStdA /\nkneeStdTail10 / kneeStdTail00",
         NEUTRAL, 8.8)
    _box(ax, 0.36, 0.81, 0.24, 0.11,
         "预测：decoded std\n30–36 MeV（现 1.42×）", GREY, 8.6)
    _box(ax, 0.63, 0.80, 0.35, 0.13,
         "pre-declared kill：\nwithin-z 达标但 decoded std 降不到 ~36 MeV",
         ORANGE, 8.6)

    ax.add_patch(FancyArrowPatch((0.32, 0.865), (0.36, 0.865), arrowstyle="-|>",
                                 mutation_scale=14, color="#444444"))
    ax.add_patch(FancyArrowPatch((0.60, 0.865), (0.63, 0.865), arrowstyle="-|>",
                                 mutation_scale=14, color="#444444"))
    ax.add_patch(FancyArrowPatch((0.805, 0.80), (0.805, 0.752), arrowstyle="-|>",
                                 mutation_scale=14, color="#444444"))
    _box(ax, 0.645, 0.665, 0.32, 0.08,
         "readout（唯一在跑的实验，等它）", "#444444", 8.6)

    _box(ax, 0.03, 0.44, 0.42, 0.14,
         "分支 A（kill 触发）\n估计量不是绑定的 ⇒ 剩余 = mean map ~20 MeV 残差\n"
         "→ P3 重设计：pT-分辨的均值图约束（I6 的逐 pT 目标）",
         BAD, 8.6)
    _box(ax, 0.55, 0.44, 0.42, 0.14,
         "分支 B（tail 轴成功）\n核形状定案 ⇒ 焦点同样转到 mean map 残差\n"
         "→ 同 A 的下游，但核不再是嫌疑对象",
         OK, 8.6)
    ax.add_patch(FancyArrowPatch((0.70, 0.665), (0.42, 0.585), arrowstyle="-|>",
                                 mutation_scale=14, color=BAD))
    ax.add_patch(FancyArrowPatch((0.86, 0.665), (0.80, 0.585), arrowstyle="-|>",
                                 mutation_scale=14, color=OK))

    _box(ax, 0.03, 0.20, 0.29, 0.17,
         "并行：拿配对数据\n① ppzee 331,699 + 160,000 对（现在）\n"
         "② CMS 12353 → Z→μμ pilot\n③ Delphes 低质量 + 固定 truth 重放",
         NEUTRAL, 8.4)
    _box(ax, 0.36, 0.20, 0.28, 0.17,
         "并行：写论文（现在就写）\n窄定理 + 可证伪反例\n"
         "五个否证机制 + 实测证据\n正结果决定升级哪些结论",
         OK, 8.4)
    _box(ax, 0.68, 0.20, 0.29, 0.17,
         "并行：修硬伤\n84 MeV 出处（自有拟合）\nFSR 论点失效\n"
         "Delphes 默认卡不可用",
         ORANGE, 8.4)

    _box(ax, 0.02, 0.03, 0.95, 0.11,
         "战略过滤器：每个新实验必须引入一个外部原料（配对数据 / 文献标定 / 外供核）"
         "或施加一个结构约束（冻结 / 容量 / 分量结构）\n"
         "换 transformer、加深 flow、继续调 loss —— 都已被证据反向指示",
         "#2f3b52", 9.0, bold=True)

    fig.tight_layout()
    _save(fig, "08_decision_tree.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig01_summary()
    fig02_counterexample()
    fig03_variance_budget()
    fig04_noise_channel()
    fig05_refuted()
    fig06_ood_pt()
    fig07_kernel()
    fig08_decision_tree()


if __name__ == "__main__":
    main()
