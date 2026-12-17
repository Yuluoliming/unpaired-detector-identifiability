#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Chapter 1 (project overview) figures for the FIG1 progress pack.

Items: 1_01 schedule gantt, 1_02 pipeline schematic, 1_03 completed tasks,
1_04 key decisions.  All inputs are read-only project documents; no model is run.
"""
from __future__ import annotations

import datetime as dt
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

import fig1_common as f1

f1.limit_threads(2)

D = dt.date

GREEN_FC, GREEN_EC = "#CDE8D2", "#2E7D32"
AMBER_FC, AMBER_EC = "#FCE3B8", "#C2740A"
GREY_FC, GREY_EC = "#EDEFF2", "#8A9099"
GATE_C = "#B2182B"


# ---------------------------------------------------------------- 1_01 gantt
def item_1_01():
    f1.begin(
        "1_01", kind="fig",
        title_zh="项目总时间表：P0–P5 阶段、任务与关卡（2026-11 → 2027-04）",
        ppt="第1章 项目概况",
        note=("阶段窗口、关卡日期取自 docs/PLAN_v1.6.md §5；状态按 2026-11-07 实际进展标注。"
              "计划中的日期是目标值而非承诺（PLAN §5 原话）。"),
        status_label="",
    )
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.6.md", "§5 时间线：阶段/周/日期/内容/状态表")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.6.md", "§5 关卡：G1（11-06）、G2（12-18）、G3（01-25）、G4（02-26）")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.6.md", "§5 表末行：后续 2027 夏 workshop 短文")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T7b_STATUS.md", "S8/S9 段落", "T7b 第二段自 2026-11-07 起运行")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a_STATUS.md", "status", "T8a 于 2026-11-07 完成")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a-r_STATUS.md", "status", "T8a-r 于 2026-11-07 完成")
    f1.extra("P0/P1 于 11-06 提前完成；T4c 11-07 完成（PLAN §5 表头说明）。")

    # (label, start, end, status, inside-label)
    rows = [
        ("P0 data",   D(2026, 11, 6),  D(2026, 11, 7),  "done",   ""),
        ("P1 skeleton", D(2026, 11, 6), D(2026, 11, 6), "done",   ""),
        ("P2 K_sim",  D(2026, 11, 6),  D(2026, 12, 18), "active", "T6 · T7a\nT7b stage 1"),
        ("P3 prep",   D(2026, 11, 9),  D(2026, 11, 27), "active", "T8a\nT8a-r2"),
        ("pause",     D(2026, 12, 21), D(2027, 1, 3),   "plan",   "(pause)"),
        ("P3 T$_\\theta$", D(2026, 12, 7), D(2027, 1, 25), "plan", "T8b · T9"),
        ("P4 real data", D(2027, 1, 26), D(2027, 2, 26), "plan", "T10"),
        ("P5 release", D(2027, 3, 1),  D(2027, 4, 2),   "plan",   "T11"),
    ]
    status_style = {"done": (GREEN_FC, GREEN_EC, 1.6),
                    "active": (AMBER_FC, AMBER_EC, 1.8),
                    "plan": (GREY_FC, GREY_EC, 1.1)}

    fig = plt.figure(figsize=f1.SIZES["full"])
    fig.set_layout_engine("none")
    ax = fig.add_axes([0.135, 0.155, 0.845, 0.685])

    ymax = len(rows) - 0.45
    ax.set_ylim(ymax, -0.95)
    ax.set_xlim(D(2026, 10, 27), D(2027, 4, 18))

    # month grid
    months = [D(2026, 11, 1), D(2026, 12, 1), D(2027, 1, 1), D(2027, 2, 1),
              D(2027, 3, 1), D(2027, 4, 1)]
    for m in months:
        ax.axvline(m, color="#D8DCE1", lw=0.8, zorder=0)
    labels = ["Nov\n2026", "Dec", "Jan\n2027", "Feb", "Mar", "Apr"]
    ax.set_xticks(months)
    ax.set_xticklabels(labels)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False, top=True,
                   labeltop=True, pad=6, length=0)
    ax.tick_params(axis="y", length=0, pad=6)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color("#9AA0A6")

    for i, (lab, s, e, st, inner) in enumerate(rows):
        fc, ec, lw = status_style[st]
        n = (e - s).days
        if n <= 2:
            ax.plot([mdates.date2num(s if n == 0 else s + dt.timedelta(days=n / 2.0))], [i],
                    marker="s", ms=10, mfc=fc, mec=ec, mew=lw, zorder=3)
        else:
            ax.broken_barh([(mdates.date2num(s), n)], (i - 0.21, 0.42),
                           facecolors=fc, edgecolors=ec, linewidth=lw, zorder=2)
            if inner:
                ax.text(s + dt.timedelta(days=n / 2.0), i, inner, ha="center", va="center",
                        fontsize=11.2, color="#1A1A1A", zorder=4, linespacing=1.25)

    # task labels for the two one/two-day phases (drawn to the right of the markers)
    ax.text(D(2026, 11, 9), 0, "T4 · T4b · T4c", ha="left", va="center", fontsize=11.2,
            color="#1A1A1A")
    ax.text(D(2026, 11, 9), 1, "T5", ha="left", va="center", fontsize=11.2, color="#1A1A1A")

    # gates
    gates = [(D(2026, 11, 6), "G1"), (D(2026, 12, 18), "G2 (2-tier)"),
             (D(2027, 1, 25), "G3"), (D(2027, 2, 26), "G4")]
    for g, lab in gates:
        ax.axvline(g, color=GATE_C, lw=1.2, ls=(0, (4, 3)), zorder=1, alpha=0.9)
        ax.text(g, -0.72, lab, ha="center", va="center", fontsize=11.2, color=GATE_C,
                fontweight="bold")

    # arXiv target
    ax.plot([mdates.date2num(D(2027, 4, 2))], [7], marker="*", ms=15, color=GATE_C,
            zorder=5, clip_on=False)
    ax.annotate("arXiv target\n(early Apr 2027)", xy=(D(2027, 4, 2), 6.58),
                xytext=(D(2027, 4, 2), 6.30), fontsize=11.2, color=GATE_C, ha="right",
                va="center")

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=12)

    handles = [
        Patch(fc=GREEN_FC, ec=GREEN_EC, lw=1.6, label="completed"),
        Patch(fc=AMBER_FC, ec=AMBER_EC, lw=1.8, label="in progress"),
        Patch(fc=GREY_FC, ec=GREY_EC, lw=1.1, label="not started"),
        Line2D([0], [0], color=GATE_C, ls=(0, (4, 3)), lw=1.2, label="gate G1–G4"),
        Line2D([0], [0], marker="*", color=GATE_C, ls="none", ms=12, label="arXiv target"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=11,
               handlelength=1.8, columnspacing=2.0, bbox_to_anchor=(0.55, 0.008))

    f1.save(fig, "1_01_schedule_gantt")


# ---------------------------------------------------------------- 1_02 schematic
def _box(ax, x0, x1, y0, y1, title, body, fc, ec, title_size=12.4):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0.004,rounding_size=0.015",
                                fc=fc, ec=ec, lw=1.5, zorder=2))
    cx = 0.5 * (x0 + x1)
    h = y1 - y0
    ax.text(cx, y1 - 0.235 * h, title, ha="center", va="center", fontsize=title_size,
            fontweight="bold", zorder=3)
    ax.text(cx, y0 + 0.37 * h, body, ha="center", va="center", fontsize=11.0,
            zorder=3, linespacing=1.45)


def _arrow(ax, p0, p1, dashed=False, color="#444444", lw=1.35, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=14,
                                 lw=lw, color=color, zorder=4,
                                 shrinkA=0, shrinkB=0,
                                 linestyle=(0, (4, 3)) if dashed else "solid",
                                 connectionstyle="arc3,rad=%s" % rad))


def item_1_02():
    f1.begin(
        "1_02", kind="fig",
        title_zh="系统示意：条件生成器 K_sim + 数据锚点约束的修正层 T_θ",
        ppt="第1章 方法总览",
        note=("结构取自 PLAN_v1.6 §3.1–§3.4（接口、K_sim、T_θ、正向折叠与 Fisher）与 §0。"
              "示意图不含数值；N_os = 50 为 D41 名义过采样数。"),
        status_label="",
    )
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.6.md", "§3.1 接口：输入 (q, pT, η, φ) + z，输出 reco (pT, η, φ)")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.6.md", "§3.2 K_sim：条件 RQS 流，条件 (q, 1/pT, η, sinφ, cosφ)")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.6.md", "§3.3 T_θ：scale A(η)、ε(η)、M(η,φ) 与分辨率卷积")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.6.md", "§3.4 正向折叠：嵌入法 truth（D41）、N_os = 50、Fisher F = JᵀΣ⁻¹J")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.6.md", "§0 一句话设计")

    fig = plt.figure(figsize=f1.SIZES["full"])
    fig.set_layout_engine("none")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    sim_fc, sim_ec = "#E8F1FA", "#1F77B4"
    cal_fc, cal_ec = "#FDF2E3", "#D97706"

    # row 1: generator + correction layer + output
    _box(ax, 0.015, 0.185, 0.66, 0.86, "Gen $\\mu$",
         "CMS 2012 open sim\nrecord 12353", sim_fc, sim_ec)
    _box(ax, 0.225, 0.425, 0.66, 0.86, "$\\mathbf{K_{sim}}$",
         "conditional spline flow\n$c=(q,1/p_T,\\eta,\\phi),\\ z$", sim_fc, sim_ec)
    _box(ax, 0.465, 0.665, 0.66, 0.86, "$\\mathbf{T}_{\\theta}$",
         "$A(\\eta),\\ \\varepsilon(\\eta),\\ q\\,M(\\eta,\\phi)$\n+ Gaussian resolution", sim_fc, sim_ec)
    _box(ax, 0.705, 0.985, 0.66, 0.86, "Reco $\\mu$",
         "$(p_T,\\eta,\\phi)$; $q_{\\rm reco}=q_{\\rm gen}$\nONNX opset 21 + Python API", sim_fc, sim_ec)

    for x0, x1 in ((0.185, 0.225), (0.425, 0.465), (0.665, 0.705)):
        _arrow(ax, (x0, 0.76), (x1, 0.76))


    # row 2: data anchors -> embedding truth -> forward folding -> Fisher
    _box(ax, 0.015, 0.215, 0.28, 0.48, "Data anchors",
         "J/$\\psi$, $\\psi$(2S), $\\Upsilon$, Z\n2012 DoubleMuParked", cal_fc, cal_ec)
    _box(ax, 0.245, 0.485, 0.28, 0.48, "Embedding truth (D41)",
         "$m\\to m_{\\rm PDG}$, FSR kernel\n$N_{\\rm os}=50$ per pair", cal_fc, cal_ec,
         title_size=11.9)
    _box(ax, 0.515, 0.755, 0.28, 0.48, "Forward folding",
         "$K_{\\rm sim}\\circ T_\\theta$ per $(\\eta,\\phi)$ cell\n$\\to$ peak $m$ and $\\sigma$", cal_fc, cal_ec)
    _box(ax, 0.785, 0.985, 0.28, 0.48, "Fisher constraint",
         "$F=J^{\\top}\\Sigma^{-1}J$\ndata fixes identifiable $\\theta$", cal_fc, cal_ec)

    for x0, x1 in ((0.215, 0.245), (0.485, 0.515), (0.755, 0.785)):
        _arrow(ax, (x0, 0.38), (x1, 0.38))

    # dashed: the same trained model is reused in the forward folding
    _arrow(ax, (0.335, 0.655), (0.575, 0.485), dashed=True, color="#7A5C00", lw=1.2)
    _arrow(ax, (0.585, 0.655), (0.640, 0.485), dashed=True, color="#7A5C00", lw=1.2)
    ax.text(0.375, 0.605, "same model", fontsize=11.0, color="#7A5C00", ha="left",
            va="center", zorder=6,
            bbox=dict(fc="white", ec="none", pad=1.0))

    # feedback: Fisher constrains T_theta
    _arrow(ax, (0.800, 0.485), (0.660, 0.655), color=GATE_C, lw=1.4)
    ax.text(0.688, 0.585, "constrains $\\theta$", fontsize=11.0, color=GATE_C,
            ha="left", va="center", zorder=6,
            bbox=dict(fc="white", ec="none", pad=1.0))

    ax.text(0.015, 0.180,
            "Solid arrows: flow of quantities.  Dashed: trained K$_{\\rm sim}$ and T$_\\theta$ reused in the forward folding.",
            fontsize=11.0, color="#333333", ha="left", va="center")
    ax.text(0.015, 0.125,
            "Only Fisher-identified directions are fitted; the rest stay at simulation values (systematic).",
            fontsize=11.0, color="#333333", ha="left", va="center")

    f1.save(fig, "1_02_pipeline_schematic")


# ---------------------------------------------------------------- 1_03 tasks
def item_1_03():
    f1.begin(
        "1_03", kind="tab",
        title_zh="已完成与进行中的任务（截至 2026-11-07）",
        ppt="第1章 进展一览",
        note=("状态与日期按 docs/ 下各 T* 报告的记录；T7b 第二段与 T8a-r2 为进行中。"),
        status_label="",
    )
    for p in ("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T1_DATA_INVENTORY_REPORT.md", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T2_LITERATURE_REPORT.md",
              "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T2b_LITERATURE_ADDENDUM_REPORT.md", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T3_DATA_VERIFICATION_REPORT.md",
              "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T4_P0_REPORT.md", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T4b_FSR_REPORT.md", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T4c_REPORT.md",
              "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T5_SKELETON_REPORT.md", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T6_REPORT.md", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T7a_REPORT.md",
              "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T7b_STAGE1_REPORT.md", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a_REPORT.md", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a-r_REPORT.md",
              "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T7b_STATUS.md", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/DECISION_MEMO_T8a-r_2026-11-07.md"):
        f1.src(p, "全文/状态段")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.6.md", "§8 共同任务表", "任务编号与阶段归属")

    headers = ["任务", "内容", "日期", "状态", "报告/产出"]
    rows = [
        ["T1", "数据盘点：记录、派生集与可用统计量", "2026-11-05", "完成", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T1_DATA_INVENTORY_REPORT.md"],
        ["T2", "文献调研：工具、方法与人物", "2026-11-05", "完成", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T2_LITERATURE_REPORT.md"],
        ["T2b", "补充文献：8 条种子（K1–K8）", "2026-11-06", "完成", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T2b_LITERATURE_ADDENDUM_REPORT.md"],
        ["T3", "数据核实：V0–V8 八项", "2026-11-06", "完成", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T3_DATA_VERIFICATION_REPORT.md"],
        ["T4", "电荷/φ 结构、派生集 v1、电荷误判率、prior 溯源、补生成 Υ", "2026-11-06", "完成", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T4_P0_REPORT.md"],
        ["T4b", "带 FSR 的 onia prior；FSR 对锚点的影响", "2026-11-06 → 11-07", "完成", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T4b_FSR_REPORT.md"],
        ["T4c", "偏置 onia prior、交叉检查、逐格 FSR、旧 OTUS prior 溯源", "2026-11-07", "完成", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T4c_REPORT.md"],
        ["T5", "工程骨架：仓库、环境、schema、CI、number_map、ONNX 空壳", "2026-11-06", "完成", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T5_SKELETON_REPORT.md"],
        ["T6", "B0 基线、V-sim 指标套件、跨过程前缀子集", "2026-11-06", "完成", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T6_REPORT.md"],
        ["T7a", "零参照修复、B0 重跑、跨过程全量下载、TTbar Δφ 诊断、ONNX 可行性、B0φ/B0e/B5", "2026-11-06", "完成", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T7a_REPORT.md"],
        ["T7b 第一段", "口径 B′、基线重算、B5 重训、判定工具修正、空机测速", "2026-11-07", "完成", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T7b_STAGE1_REPORT.md"],
        ["T8a", "K5 复核、锚点拟合模型修复（D51）、fsr_v2、嵌入法 truth、closure、新锚点表", "2026-11-07", "完成", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a_REPORT.md"],
        ["T8a-r", "锚点修复复核：29 个 JSON（closure 见第 6 章）", "2026-11-07", "完成", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a-r_REPORT.md"],
        ["T7b 第二段", "12 个配置训练（8 cNF + 2 CFM 进行中）、val 选择、种子稳定性、test、G2", "自 2026-11-07", "进行中", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T7b_STATUS.md"],
        ["T8a-r2", "Z 事例补充生成（5 万个）", "自 2026-11-07", "进行中", "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/DECISION_MEMO_T8a-r_2026-11-07.md"],
    ]
    f1.save_table("1_03_completed_tasks", headers, rows,
                  caption="Note: dates are the recorded execution dates; T4b spans two days.")


# ---------------------------------------------------------------- 1_04 decisions
def item_1_04():
    f1.begin(
        "1_04", kind="tab",
        title_zh="主要设计决定（D1–D51 中 16 条）",
        ppt="第1章 关键决定",
        note="决定文字为 PLAN_v1.6 §2 决策日志的压缩；编号、依据与日期与原文一致。",
        status_label="",
    )
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.6.md", "§2 决策日志 D1–D51 表")

    headers = ["编号", "决定", "关键依据", "日期", "影响"]
    rows = [
        ["D1", "主力 MC 用 record 12353 DYJetsToLL（约化 NanoAOD，30,458,871 事例）", "20/20 格配对覆盖；低 pT 约 413 万 μ", "11-05", "训练数据基础"],
        ["D4", "训练配对：|pdgId|=13 且 ΔR<0.1、|dxy|<0.05 cm（v1.5 起 ΔR<0.01，见 D33）", "|13| 内 6.1% 几何错配；位移组 σ68 为孤立组的 1.14–14.8 倍", "11-06", "数据集 v1 定义"],
        ["D7", "网络用 MLP + 条件 RQS 流；CFM 作对照", "单对象、低维、无集合结构", "11-06", "K_sim 结构"],
        ["D14", "训练口径默认 B′（ΔR<0.01 且 pass_dxy==1）；A′ 只作敏感性", "B 与 A 的 train r_k σ68 差 2%", "11-06", "全部指标口径"],
        ["D19", "G1 结论：M 项是修正重点；锚点按两 μ 的 (η, φ) 联合分格；Υ 用 1S+2S+3S 联合", "T4 E1：数据 M 型结构与模拟显著不同，尤其前向", "11-06", "T_θ 的 M(η,φ)；P4 锚点"],
        ["D21", "零参照对称设计：truth 前半 vs 后半；两半按 event%20（val 1/11）", "T6：原设计零参照被抬高", "11-06", "V-sim 判据"],
        ["D25", "基线集合 B0 / B0φ / B0e / B5", "回答“网络是否只赢了稻草人”", "11-06", "G2 对照"],
        ["D28", "G2 两层：第一层决定交付模型用不用神经网络；第二层决定能否称 SOTA", "用户要求“明显优于、SOTA 最好”", "11-06", "G2 判据结构"],
        ["D33", "口径 B′：gen 匹配收紧为 ΔR<0.01，用于训练/val/test/跨过程全部指标", "T7a J6：TTbar Δφ 尾部 100% 落在 ΔR≥0.01 的 0.964% 行中", "11-06", "所有指标重算"],
        ["D35", "两半划分：val/test 用 event%20，跨过程集用 event%2", "跨过程集未切分过", "11-06", "数据切分"],
        ["D41", "onia truth 改用嵌入法：数据峰窗（边带减除）→ 在 m_PDG 重建 → 加 fsr_v2 辐射核 → N_os=50", "T4c：Pythia 逐事例生成追不上数据精度", "11-07", "取代 Pythia prior 作正式 truth"],
        ["D45", "C6 测稳态吞吐：空机检查 + 批 1e6 连续 60 s、取最后 30 s 中位数", "T7b S6：进程静默后吞吐降到 1/4–1/5 且不恢复", "11-07", "速度判定"],
        ["D47", "接受 B5 ≡ B0e，不再修改 B5", "T7b S4：修订后 B5 早停仍保留初始权重", "11-07", "基线关系"],
        ["D49", "FSR 进 Fisher：s_FSR 作 nuisance 方向；拟合必须用带 FSR 的 truth", "dimuon_anchor 第七轮：FSR 约解释 J/ψ 峰位偏移的 62%", "11-07", "T_θ 拟合与系统误差"],
        ["D50", "dimuon_anchor 全链路用数据重建 truth，onia 的 FSR 被响应吸收；引用其数字以第八轮后版本为准", "UPSTREAM_dimuon_anchor_round7", "11-07", "上游数字口径"],
        ["D51", "锚点拟合模型修复五项：似然、Z 的 Voigt、onia 辐射尾、Υ 联合、逐格收敛", "dimuon_anchor：Z 的 γ 撞边界；Υ 前向 χ²/ndf 最高 897", "11-07", "T8a 执行；P4 锚点"],
    ]
    f1.save_table("1_04_key_decisions", headers, rows,
                  caption="Source: docs/PLAN_v1.6.md §2 (decision log). Dates are month-day of 2026.")


def main():
    print("ROOT =", f1.ROOT, "| commit =", f1.COMMIT)
    f1.guard("1_01", item_1_01, "项目总时间表", "第1章 项目概况")
    f1.guard("1_02", item_1_02, "系统示意", "第1章 方法总览")
    f1.guard("1_03", item_1_03, "已完成任务表", "第1章 进展一览", kind="tab")
    f1.guard("1_04", item_1_04, "主要决定表", "第1章 关键决定", kind="tab")
    print("CH1 DONE")


if __name__ == "__main__":
    main()
