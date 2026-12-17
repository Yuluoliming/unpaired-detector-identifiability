import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/mc/00_mg5_pythia_setup.md")
s = p.read_text(encoding="utf-8")
s = s.replace("$603{,}520$ pairs survive a per-resonance mass", "$680{,}610$ pairs survive a per-resonance mass")
s = s.replace("603,520 对", "680,610 对")
s = s.replace("| J/ψ / ψ(2S) / Υ(1S) / Υ(2S) | Pythia `Onia:all(3S1)` | 上限 30 万/态 | `work/zpriors/zwriter_v2.csv` |",
              "| J/ψ / ψ(2S) / Υ(1S) / Υ(2S) | Pythia `Onia:all(3S1)`（200 万事例，70 分钟） | 300,000 / 270,805 / 17,262 / 4,888 | `work/zpriors/zwriter_v2.csv` |")
add = """

## 7.5 统计量已经不再是限制（一条重要的负面结果）

把先验从 603,520 增到 **680,610** 对（ψ(2S) +36%，Υ(1S) +36%）后重测触发效率：

| 区域 | KS(y) 旧 | KS(y) 新 |
| --- | --- | --- |
| J/ψ | 0.273 | 0.273 |
| ψ(2S) | 0.341 | 0.362 |
| Υ(1S) | 0.134 | 0.170 |

**统计量涨 40%，KS 几乎不动**（甚至略差）。结论：剩余偏差**不是统计量限制，而是 ε 模型的形式限制**
——用 pair pT 的单变量重加权无法同时复现 y 和 |η| 分布。

要继续压下去，必须换形式：二维 ε(pT, |η|)，或者把 ε 直接作为**逐事例接受概率**接进模拟器的采样循环。
在那之前，"KS 0.13–0.36"就是这个方法的精度天花板，系统误差表里已按此登记。

encoder 在同一更大先验下稳定（J/ψ 0.858、ψ(2S) 0.821、留出 Υ(1S) **0.719**，3/3 PASS，质量精确）。
"""
p.write_text(s + add, encoding="utf-8", newline="\n")

q = pathlib.Path("ENGINEERING_SUMMARY.md")
t = q.read_text(encoding="utf-8")
t = t.replace("| z-space 先验总计 | **603,520 对**，逐源质量峰全部过验证 |",
              "| z-space 先验总计 | **680,610 对**（ψ2S 270,805 / Υ1S 17,262），逐源质量峰全部过验证 |")
t = t.replace("| 触发效率 | 可测：KS(y) **0.13–0.34**（独立观测量） |",
              "| 触发效率 | 可测：KS(y) **0.17–0.36**（独立观测量）；统计量已非限制，属**形式限制** |")
q.write_text(t, encoding="utf-8", newline="\n")
print("docs updated")
