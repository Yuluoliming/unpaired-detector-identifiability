import pathlib
p = pathlib.Path("MANUAL.md")
s = p.read_text(encoding="utf-8")
old = "## 11. 已知限制（未解决）"
new = """## 11. 已知限制（含本轮已解决项）

### 已解决的

| # | 限制 | 结论 | 制品 |
| --- | --- | --- | --- |
| 1 | 无冻结测试集 | **已解决**：只在 12 个样本内 J/ψ 桶上重放选择，仍选中 `f_tail=0.06`（loss/bin 0.00023 vs 0.00029），原泄漏未改变决定 | `results/ml/frozen_testset_replay.json` |
| 3 | 无 Rochester 基线 | **已解决**：Rochester 型解析族用同一批 J/ψ 锚点标定，样本外 14/21=67% vs 神经 18/24=75%；样本内 loss/bin 0.0253 vs 0.00023（差 110 倍）。该基线自己把 σ_φ 压到 0.022 mrad、加大动量项来补偿——**独立复现了 §2.6 的因子 2 简并** | `results/ml/rochester_baseline.json` |
| 1b | 真值样本被 `KIN_LOAD_CAP` 截断 | **已解决**：原来 40 万上限由所有切片共享，第一个 J/ψ 切片只拿到 2,335/21,982 个事例，真值 bootstrap 误差 ~1.5%（锚点的 4 倍）。现为 CLI 参数 `--kin-cap`；实测 400k→16M 后每切片比值最多变 1.5%，闭合 29/36→30/36 | `results/ml/kincap_comparison.json` |

### 未解决的

"""
assert old in s
s = s.replace(old, new, 1)
# append the volume/statistics section before the Z positioning section
anchor = "## 12. Z 在本项目中的定位（结论）"
add = """## 11b. 数据量与统计不确定性

| 区域 | 锚点窗内事例 | 可用切片 | 锚点统计误差（中位） | 闭合模型散布 | 统计/模型 |
| --- | --- | --- | --- | --- | --- |
| J/ψ | 6,760,474 | 19 | **0.35%** | 4.67% | 0.06 |
| ψ(2S) | 1,125,691 | 11 | **2.73%** | 3.13% | 0.76 |
| Υ(1S) | 1,050,268 | 10 | **3.70%** | 5.54% | 0.67 |
| Υ(2S) | 357,791 | **2** | 13.98% | — | — |
| Z | 6,931,519 | 3 | 1.93% | — | — |

**关键结论**

1. **J/ψ 统计量充足**（锚点误差是模型散布的 6%）；**ψ(2S)/Υ(1S) 是统计与模型同量级**；
   **Υ(2S) 不可用**（14%，只 2 个可用切片）。
2. **2σ 兼容性判据救不回任何失败切片**（29/36 → 29/36）：7 个失败都不是统计涨落。
3. **Υ(1S) 的闭合精度被锚点锁死在 ~3.7%**，与模型无关；要压到 0.2% 需约 342 倍
   更多事例，而**已用光全部 Run2012 开放数据**——这是数据集极限。
4. **不要按数量匹配 x 与 z**：实测真值样本 40 万→1600 万（40 倍）几乎无变化。
   正确目标是 **ε_truth ≪ ε_anchor**，而 z 侧统计可以免费提高。
5. **唯一真正受 z 数量限制的是 DY 连续谱模板**（107,194 对 / 84 bin ≈ 1,300/bin，
   bin 间噪声 ~3%）——它限制 Z 的三分量分解，值得加产。

制品：`results/ml/data_volume_and_statistics.json`、`closure_with_statistics.json`、
`prior_statistics_budget.json`、`kincap_comparison.json`。

""" + anchor
s = s.replace(anchor, add, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("MANUAL.md updated: resolved limitations + data-volume section")
