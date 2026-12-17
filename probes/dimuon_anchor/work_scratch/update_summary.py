import pathlib
p = pathlib.Path("ENGINEERING_SUMMARY.md")
s = p.read_text(encoding="utf-8")
old = "| σₘ/μ 质量无关性 | 3.10→91.19 GeV 塌缩到同一条 \\|η\\| 曲线（0.68%→1.8%） |"
new = ("| σₘ/μ 质量无关性 | **已收窄至 3.10–9.46 GeV**（离散 13%）。原"3.10→91.19 GeV"结论撤回："
       "Z 的\"高斯分辨率\"与线形不可分离（γ 自由 828 MeV / γ 固定 PDG 1477 MeV，逐 \\|η\\| 相差 1.8 倍） |")
assert old in s, "sigma line not found"
s = s.replace(old, new)
s = s.replace("| 合成 5 参数探测器族拟合不了锚点 | 结构性无法拟合 | \"用简单参数族就够\"这个省事假设 |",
              "| 合成 5 参数探测器族拟合不了锚点 | 结构性无法拟合 | \"用简单参数族就够\"这个省事假设 |\n"
              "| **Z 的 Voigt 分辨率先验反解\"差 66%\"** | γ 自由拟合落在 3.5–5.1 GeV，σ 从 828 变 1477 MeV | **参照本身是坏的；修正后两者差 9%** |")
s = s.replace("| 形状目标（7 分位累积占比） | 靶子被背景污染，与高斯核心矛盾 | 该路线不可用 |",
              "| 形状目标（7 分位累积占比） | 靶子被背景污染，与高斯核心矛盾 | 该路线不可用 |\n"
              "| 成对质量约束 encoder | 逐缪子 pT 残差 1.575% → 2.512%（1.59×） | 共同 pT 尺度把角分辨率误差错归到 pT |")
s = s.replace("## 10. 沉淀的规律（SOP）",
"""## 9b. 当前交付物（本轮新增）

| 件 | 位置 |
| --- | --- |
| 论文 PDF（5 页，5 图，Nature 版式，行号） | `paper/main.pdf` |
| 论文源码 | `paper/main.tex` |
| 投稿分析 | `docs/paper/00_venue_analysis.md` |
| 绘图规范（实现） | `code/plots/style.py` |
| 绘图规范（文档） | `docs/plots/style_guide.md` |
| Z 锚点更正脚本 | `code/anchor_z_fixed.py` |
| Encoder（贝叶斯后验 + 成对质量约束） | `code/ml/encoder.py`、`encoder_pair.py`、`validate_encoder.py` |

## 10. 沉淀的规律（SOP）""")
s = s.replace("7. **验收口径**：无独立 Oracle。所有\"通过\"均为候选结论 + 可复现证据链。",
"""7. **截断的参照不是参照。** Voigt 的自由洛伦兹宽度会与高斯宽度简并：
   γ 落在 1.998–5.06 GeV（PDG 2.495），据此得出的"差 66%"是伪结论；
   固定 γ 后两者差 9%。任何 Voigt 提取的"高斯部分"必须声明 γ 是否固定。
8. **验收口径**：无独立 Oracle。所有"通过"均为候选结论 + 可复现证据链。""")
p.write_text(s, encoding="utf-8", newline="\n")
print("ENGINEERING_SUMMARY updated")
