import pathlib
p = pathlib.Path("ENGINEERING_SUMMARY.md")
s = p.read_text(encoding="utf-8")
old_start = s.index("## 1. 一页结论")
old_end = s.index("## 2. 系统架构")
new = """## 1. 一页结论（Loop 更新）

| # | 目标 | 完成度 | 一句话状态 |
| --- | --- | --- | --- |
| 1 | 学到可靠的探测器响应 | **~70%** | 宽度/标度/先验保真/Z 区谱闭合已量化；共模测出上界 ρ<2%；**尾部与触发效率不可从本数据辨识** |
| 2 | 回答"需要多少信息" | **~85%** | 曲线已交付；真实数据版被证明不可用作标度律 |
| 3 | 验证过的快模拟器 | **~78%** | 28/36 + 峰位 + **encoder 3/3 PASS** + **往返闭合 3/3 PASS**；夸克偶素谱与效率未做 |
| 4 | 可复现论文成果 | **~75%** | 6 页 PDF、6 图、样式规范、Significance、系统误差预算、撤回记录；缺数据/代码发布与作者信息 |

### Loop 本轮新增（全部有制品）

| 项 | 结果 | 制品 |
| --- | --- | --- |
| Encoder（四参数约束运动学拟合） | 逐缪子 pT 残差 J/ψ 0.851、ψ(2S) 0.823、**留出 Υ(1S) 0.722**；质量精确到 0 | `results/ml/encoder_kinfit.json` |
| x→z→x 往返闭合 | 展宽 1.000 / 0.996 / 0.993，KS 0.003–0.004，**3/3 PASS** | `results/ml/cycle_test.json` |
| 谱闭合（Z 区，信号主导） | KS(pair pT)=0.043、KS(muon pT)=0.170 | `results/ml/spectra_closure.json` |
| S/B 量化 | J/ψ **3.82**、ψ(2S) 0.37、Υ(1S) 0.43 | `results/ml/signal_over_background.json` |
| 事件级共模上界 | ρ < 2%（锚点宽度约束） | `results/ml/common_mode.json` |
| 系统误差预算 | 8 项已测 / 3 项未测 | `results/systematics/budget.json` |

### 目标 1 未达 75% 的原因（物理，不是工作量）

尾部与触发效率**不能被现有数据辨识**：尾部超出锚点敏感范围（先验给定），
触发效率需要高 pT 先验样本（当前 J/ψ 先验仅 4,042 事例，数据中位 pT 14.3 GeV）。
不放宽标准、不编数字。

"""
s = s[:old_start] + new + s[old_end:]
p.write_text(s, encoding="utf-8", newline="\n")
print("scorecard updated")
