import pathlib
p = pathlib.Path("MANUAL.md")
s = p.read_text(encoding="utf-8")
old = "## 11. 已知限制（含本轮已解决项）"
new = """## 11. 已知限制（评审七条处置后的状态）

> 2026-10-22 外部评审 7 条意见的处置结果。编号对应评审条目。

| 评审条目 | 处置 | 制品 |
| --- | --- | --- |
| 1 pseudo-truth 逆 boost 错误 | **已修**：改为 boost→缩放→boost 回，往返 1e-13、旋转协变 0、质量 1e-10；重训后闭合 **22/36**（原 29/36 作废） | `boost_roundtrip.json`、`rebuild_verification_4vec.json`、`corrected_closure.json` |
| 2 可辨识性结论过强 | **已重做**：已知真值 + 20 个条件谱 + Jacobian/Fisher。条件数 **113**，无零方向；最弱方向 **99.6% 是 σ_φ** | `fisher_rank.json`、`fisher_rank_verdict.json` |
| 3 Z "原则上不可辨识" | **已降级**为"本分析的线形与背景描述不足"，并注明文献中 J/ψ+Z 标定是可行的 | 论文 §2.7 + Table 4 图注 |
| 4 非独立测试 | **已做**：按 `event_id` 奇偶划分，锚点各自重测，偶数训练/奇数验证 → **30/36**；并量化参考宽度半样本涨落 **中位 2.0%、最大 27%**，通过数模糊度 **±8 切片** | `split_difference.json`、`band_stability.json` |
| 5 基线比较不统一 | **已重算同口径**：解析族样本外 **80%** vs 神经 **50%**，Δ=−0.30 [−0.45,−0.15]，连续得分在 93% 重采样中解析族更好 —— **网络不占优，判为基线更优** | `baseline_matched.json`、`rochester_baseline.json` |
| 6 误差分析缺失 | **已补**：逐桶误差条（锚点拟合⊕真值 bootstrap⊕5.5% 尾部共模，中位 **5.7%**）；固定 10% 带 **22/36** 而 2σ 相容 **28/36**；信息预算图已限定为"32 参数合成族"；质量无关性已加适用条件 | `closure_uncertainties.json` |
| 7 残留、修订史、参考文献、Methods | **已清**：3 处参考文献核实修正；图内 4 处残留改源重画（Fig 3/4 曾读作废制品）；修订史全部移出正文；Methods 从 5 段扩到 12 段（数据集/选择/分箱/损失与权重/拟合/pseudo-truth/误差传播/抽样单位/基线/可复现） | `paper/main.pdf` |

### 仍然存在的（不是"没做"，是边界）

| 项 | 为什么 |
| --- | --- |
| Z 不进入本分析的锚点表 | Γ/σ=3.09，线形与背景描述不足（**本分析**，非普遍不可能） |
| μ pT > 40 GeV 无锚点 | 谱内无可用共振 |
| 尾部不可从线形标定 | 背景扣除噪声/偏差主导；保留为声明系统误差 ±5.5% |
| Υ 锚点精度 ~3.7% | 数据集极限 |
| 训练种子散布未传播 | 只用了一个种子 |
| Methods 之外无冻结测试协议 | 事件级划分是本轮所做的替代 |

## 附：早期版本的已知限制（保留为历史）"""
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("MANUAL.md: limitation table rewritten to the post-review state")
