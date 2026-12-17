import pathlib
p = pathlib.Path("MANUAL.md")
s = p.read_text(encoding="utf-8")
old = "| 1b | 真值样本被 `KIN_LOAD_CAP` 截断 |"
add = """| 6 | 尾部不是从数据学的 | **已刻画（不可在此可观测量上解决）**：线形给出的尾部测量是 −0.71%±0.34%（J/ψ，−2.1σ，方向与背景过扣一致），无正尾部；但去掉尾部（f=0）闭合掉到 **23/36**（vs 0.06 的 29–30/36），且一个切片塌到比值 0.248。原因：1.5× 宽的分量只有 4.5% 落在 3σ 外，**它主要起"加宽核心"的作用**。故尾部保留为**声明系统误差**（σ_m ±5.5% = 10% 容差的 55%） | `results/ml/tail_limitation_verdict.json`、`tail_measurability.json` |
| 1b | 真值样本被 `KIN_LOAD_CAP` 截断 |"""
assert old in s
s = s.replace(old, add, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("MANUAL.md: limitation #6 recorded as characterised")
