import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
old = """and a physics prior cannot substitute for them --- a prior-based
deconvolution of the $Z$ line shape misses the independently measured
resolution by 66\\%. These results delimit what simulation-free response
learning can and cannot deliver."""
new = """and a physics prior cannot substitute for them. In the $Z$ region a
prior-based deconvolution of the Pythia line shape returns a Gaussian
resolution of $1343\\pm2$~MeV, consistent with a Voigt fit whose Lorentzian
width is fixed to the PDG value ($1477$~MeV, 9\\% apart), and it fits the peak
better than that Voigt ($\\chi^2/\\mathrm{ndf}$ 2.97 versus 14.6). These results
delimit what simulation-free response learning can and cannot deliver."""
assert old in s, "abstract pattern not found"
s = s.replace(old, new)
p.write_text(s, encoding="utf-8", newline="\n")
print("abstract corrected")

d = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ml/03_goal_reassessment.md")
t = d.read_text(encoding="utf-8")
corr = """

---

# 8. ⚠️ 第 7 节作废：66% 是我用坏参照比出来的伪结果

**2026-10-20 更正。用户在提问中追问"我们不是在 J/ψ+Z 上训练的吗"，逼出了这次复核。**

## 8.1 事实

| 方法 | σ_G | χ²/ndf | 判断 |
| --- | --- | --- | --- |
| Voigt，**γ 自由**（原锚点用的） | **806.7 MeV**，γ = **1.9976** | — | **简并解**：γ 比 PDG 2.4952 低 20%，σ 被拉偏 |
| Voigt，**γ 固定 PDG** | **1476.6 ± 1.8 MeV** | 14.61 | 形状拟合差 |
| **先验(Pythia 线形) ⊗ Gauss** | **1342.7 ± 1.9 MeV** | **2.97** | 三者中最好 |

**模型无关**交叉核对：观测半高宽（扣背景）**4.48 GeV**。
Voigt(σ=0.807,γ=1.998) 预期 3.18 GeV（窄 23%）；先验拟合 4.70 GeV（宽 5%）。

## 8.2 结论反转

- **先验解法 1343 MeV 与"γ 固定为 PDG 的 Voigt" 1477 MeV 相差 9%，不是 66%。**
- 而且先验模型的 χ²/ndf（2.97）**远好于** 固定 γ 的 Voigt（14.6）——
  说明用真实线形（含 FSR）去卷积**比任何 Voigt 都更贴数据**。
- 所以原先"最便宜的版本失败了 66%"这句话**错在参照**，不成立。

## 8.3 代价：另一条主结论需要重审

Z 的 σ/μ 从 **0.888%（γ 自由）变成 1.627%（γ 固定）**：

| 区域 | σ/μ（含 |η| 平均） |
| --- | --- |
| J/ψ | 1.010% |
| ψ(2S) | 0.966% |
| Υ(1S) | 0.893% |
| Υ(2S) | 0.492%（仅 2 桶，本就可疑） |
| **Z（修正后）** | **1.627%** |

**"σ_m/μ 质量无关"这条结论现在有 1.6–1.8 倍的离散，Z 成了离群点。**
必须按 |η| 重做 Z 的分桶比较才能重新下结论——而那个比较是原来那张
`sigma_rel_vs_eta.png` 的基础。

## 8.4 教训（已存为全局记忆）

**Voigt 拟合里自由度留给洛伦兹宽度，会与高斯宽度简并；拿去当"分辨率参照"会
把参照本身弄错 45%（807 → 1477 MeV）。** 任何 Voigt 提取的"高斯部分"
必须声明 γ 是否固定、固定到多少，否则不可作为绝对参照。

## 8.5 仍成立的结论

第 7 节的**排除项**依然有效：σ 偏大不是位移吸收造成的（加自由位移后 σ 1343→1343），
不是没收敛（4 起点、误差 ±1.9 MeV），不是统计量（742 万对）。
第 7.4 节的**合成打靶门依然必须做**——只是它现在要验证的是"方法对不对"，
而不是"先验错没错"。
"""
d.write_text(t + corr, encoding="utf-8", newline="\n")
print("doc corrected")
