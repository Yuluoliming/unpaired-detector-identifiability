import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/analysis/00_next_stage.md")
s = p.read_text(encoding="utf-8")
add = """

---

## 7. 本轮新增：可辨识边界已实测（§3.1 的前半部分完成）

评审建议里"最有判别力的实验"，其**前半部分（证明质量峰不判别）已经做完**：

| 响应 | 单缪子 pT 误差 | 每缪子方位角涂抹 | 质量峰核心宽度 |
| --- | --- | --- | --- |
| $R_A$ | **0.997%** | 0 | 36.3 MeV |
| $R_B$ | **0.500%**（小 **2.0 倍**） | 1.50 mrad | 36.6 MeV |

**质量峰吻合到 0.87%，而单缪子动量分辨率差 2 倍。**

- 代码：`code/ml/identifiability_test.py`
- 制品：`results/ml/identifiability_test.json`
- 图：`results/figures/paper/identifiability_boundary.png`（论文图 5）
- 论文位置：新增 §2.6 *What the mass peak can and cannot identify*

### 7.1 这条结果的意义

1. **它不是我们模型的缺陷**：任何只用共振质量做校准的方法（包括 Rochester）都面对同一个简并。
   所以"我们的方法 vs Rochester"的对比**不能只看质量线形**——必须换统计量。
2. **它把评审第 1 条从逻辑论证变成了数字**：不是"可能简并"，是"因子 2 的简并，在 0.87% 的线形一致度下"。
3. **它本身可发表**：这正是评审说的"如果多种响应都能闭合、却给出不同的单缪子误差，
   这本身就能成为有价值的可辨识边界结果"。

### 7.2 §3.1 还差的后半部分

已测的是"质量峰不判别"；**未测**的是"把真值藏起来训练，事后能不能恢复单缪子响应"。

```
剩余步骤：
  1. 用 R*（不在拟合族内）生成伪数据，保留 z 但隐藏；
  2. 只用质量锚点训练 R̂；
  3. 冻结后揭示 z，比较 a 分布与 (b,c) 角度误差；
  4. 判定：质量峰过而 a/b/c 不过 → 边界结论；全过 → 才能称"响应恢复"。
```

这一步仍未做。**在它做完之前，论文只能声称"质量方向上的有效响应"。**

## 8. 口径清单（评审建议第 1 条）

已作为**论文表 1**（`tab:scope`）写进去：

| 项 | 内容 | 来源 |
| --- | --- | --- |
| 进入损失的锚点桶 | 12 个 J/ψ | 数据 |
| 计算但未使用的锚点 | Z 的 5 个 \\|η\\| 切片（同一 pT cell） | 数据 |
| 真值运动学 | 观测对的 (pT,y,φ) 在 PDG 质量处重构 | 数据（折入接受度） |
| 真值形状 | MG5+Pythia / Pythia `Onia:all(3S1)`，680,610 对 | 生成器 |
| 背景 | 高斯+二次，逐窗拟合 | 数据 |
| 触发效率 | 无可用模型（5/17/185） | — |
| 峰位基准 | 数据拟合峰位，非 PDG | 数据 |
| 开发集 | J/ψ 16（12 内样本）/ ψ2S 10 / Υ 10 | 数据 |
| **冻结测试集** | **尚未定义** | — |
"""
p.write_text(s + add, encoding="utf-8", newline="\n")
print("analysis doc updated with the measured boundary")

q = pathlib.Path("ENGINEERING_SUMMARY.md")
t = q.read_text(encoding="utf-8")
t = t.replace(
 "| 1 | 学到可靠响应 | 29/36 闭合 | 样本外闭合 **且** 判别实验给出可辨识结论 | 样本外 **18/24** ✅；判别实验 ❌ |",
 "| 1 | 学到可靠响应 | 29/36 闭合 | 样本外闭合 **且** 判别实验给出可辨识结论 | 样本外 **18/24** ✅；**边界已实测（因子 2.0 / 0.87%）** ✅；恢复测试 ❌ |")
t = t.replace(
 "| 4 | 可复现论文成果 | 8 页 PDF | + Rochester 基线 + 测试集结果 | ❌ |",
 "| 4 | 可复现论文成果 | 8 页 PDF | + Rochester 基线 + 测试集结果 | 论文 10 页含边界结果 ✅；基线 ❌；测试集 ❌ |")
q.write_text(t, encoding="utf-8", newline="\n")
print("scorecard updated")
