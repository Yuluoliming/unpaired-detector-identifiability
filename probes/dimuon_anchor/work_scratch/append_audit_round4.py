"""Append the two auditors' findings to AUDIT.md as the cross-checked record."""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
Z = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_ablation.json").read_text(encoding="utf-8"))
T = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/two_truth_routes.json").read_text(encoding="utf-8"))
S = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed_scatter.json").read_text(encoding="utf-8"))

sec = f"""
---

# 第 4 轮：两位子代理的审计回收与交叉检验

> A（定义）与 B（计算）均已完成，报告在 `work/audit_A_definitions.md` 与
> `work/audit_B_computations.md`。下表是**交叉检验后**的合并结论：凡是我自己复算过
> 的条目才标"确认"，只有子代理报告的标"单一来源"。

## 15. 最高严重度：交付模型用了 Z，而论文说它没用

| | 论文原话 | 制品 |
| --- | --- | --- |
| 表格 | 5 个 Z \\|η\\| 切片（一个 pT 格） | 实际 **3 个可用**，全在 pT 40–200 GeV |
| 正文 | "Z **一个 bin 都不贡献**" | `fit_report_v10_fixedboost.json`：`regions ["jpsi","z"]`，`bins_used 15`（**12 J/ψ + 3 Z**） |
| 图注 | "J/ψ anchors only" | 同上 |

**根因**：这三处描述的是 v6 检查点，交付的是 v10，文字没跟着换。

**我做的消融**（`--regions jpsi`，其余相同）：

| 检查点 | 损失中的 bin | 闭合 |
| --- | --- | --- |
| 交付版 v10 | 12 J/ψ + 3 Z position | **22/36** |
| 无 Z 的 v17 | 12 J/ψ | **28/36** |

**16 个格翻转，且分布在所有 pT 档**——因为网络 trunk 共享，高 pT 的约束会重塑整条响应曲线。
**这恰好证实论文自己的论证**（Z 峰位被 FSR 偏置，不该用）。

论文已加 §"The Z position term was in the delivered model, and it hurt"，如实报告 22 → 28，
并说明**交付检查点不是可用的最好那个**，以及为什么不静默换模型（下游全部数字都基于 v10）。

## 16. 交叉检验后确认并已修

| # | 条目 | 子代理 | 我的复核 | 状态 |
| --- | --- | --- | --- | --- |
| 1 | 基准表用 log 带 | B | 复算 16/21 vs 15/21 | 已修（76%/50%） |
| 2 | `two_by_two.json` 表用 log 带（22/20/29/23） | B | 重算 22/22/30/24 | 已修 |
| 3 | 真值路径"18 处不一致" | B | 制品存 16，论文写 18 | 已修 |
| 4 | 种子逐格 SD 存 0.0407 | B | 比值 SD 0.0303、log SD 0.0329，**两者都不是 0.0407** | 已修（3.0%） |
| 5 | `samesign_verdict.quotable` = 75.2/3.0 | B | 自身 `final_fit` 是 76.81/76.28 | 已修（76.5） |
| 6 | `budget.json:11` 引用 v7 制品 | B | 确认 | 已修 |
| 7 | 训练按重建分格、闭合按观测分格 | B | 代码确认；**实测影响 <1%，0 格翻转** | 已加 `--reco-binning`，默认关 |
| 8 | 38/41 无制品且写成"exactly 1.000" | A | 跑出真实值：5% 带内 38/41 | 已补 `fit_consistency.json`，措辞改"within 5%" |
| 9 | 格子坐标未说明是缪子均值 | A | 确认 | 已写明公式/边界/20 格 |
| 10 | 条件数 113 vs 96 是不同矩阵 | Lead | 确认 | 已澄清 |

## 17. 单一来源，未独立复核（登记）

| # | 条目 | 报告方 |
| --- | --- | --- |
| 1 | `shape_loss_outcome.py` 用 J/ψ 真值评 ψ(2S)/Υ | B |
| 2 | `baseline_better_frac_log2` 符号反了（0.0715 vs 0.9285） | B |
| 3 | Fisher 的 20 格里含一个失败格，却给了编造的 1% → cond 247.6 应为 288.2 | B |
| 4 | 尾部扫描混淆了 f_tail 与训练集（v10 15 bin vs v15 12 bin） | B |
| 5 | Voigt gamma 的 HWHM/FWHM 差 2 倍，"20% below PDG" vs "60% above" | A |
| 6 | `forward_validation.json` 仍用旧的逆 boost，却在清单里 | A |
| 7 | 多处 docstring 仍在描述旧的真值构造 | A |

## 18. 本轮的判断

**两位审计找到的问题，没有一条是"算错了"。** 全部是三类：
**说了一件事、做的是另一件**（Z、38/41、"exactly 1.000"）、
**同一个词两种定义**（判据、条件数、格子、n_pass）、
**制品与论文不同步**（budget 引用、种子 SD、two_by_two 表）。

**最值钱的一条是 Z 消融**：它不仅暴露了论文说错，还顺手把论文的论证**验证了一遍**——
去掉 Z 确实更好，而且好 6 个切片。
"""

p = ROOT / "AUDIT.md"
s = p.read_text(encoding="utf-8")
if "第 4 轮：两位子代理的审计回收" in s:
    print("already appended")
else:
    p.write_text(s.rstrip() + "\n" + sec, encoding="utf-8")
    print(f"appended {len(sec)} chars")
