import pathlib, json
ps = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/paper_plots/plot_summary.json").read_text(encoding="utf-8"))
P = ps["plots"]
def g(reg):
    k = f"ratio_data_simulator_{reg}_mass.png"
    return P[k]["chi2_ndf"], P[k]["median_ratio"]
rows = []
for reg, lab, nat in (("jpsi","J/ψ","样本内"), ("psi2s","ψ(2S)","留出（插值）"), ("ups1s","**Υ(1S)**","**留出（外推）**")):
    c, m = g(reg)
    rows.append(f"| {lab} | {c:.1f} | {m:.3f} | {nat} |")

p = pathlib.Path("DELIVERABLES.md")
s = p.read_text(encoding="utf-8")
old = """| J/ψ | 26.8 | 0.968 | 样本内 |
| ψ(2S) | 29.7 | 1.067 | 留出（插值） |
| **Υ(1S)** | **8.6** | **0.991** | **留出（外推）** |"""
assert old in s
s = s.replace(old, "\n".join(rows), 1)

old2 = """χ²/ndf 在 10–30 之间不是"图坏了"：峰形在百分之几的水平上有真实差异，
而每桶统计误差很小，所以很容易被分辨出来。Υ 的 8.6 是三者中最好的。"""
new2 = (f"""χ²/ndf 在 30–45 之间不是"图坏了"：峰形在百分之几的水平上有真实差异，
而每桶统计误差很小，所以很容易被分辨出来。三者中 Υ（{g('ups1s')[0]:.1f}）最低。

> 审计注：本表原先写的是 26.8 / 29.7 / **8.6**，那是用 `neural_response_v5_jpsiz.pt`
> 生成的制品。改用交付版 v7 重算后 Υ 的 χ²/ndf 由 8.6 升到 {g('ups1s')[0]:.1f} ——
> 旧数字来自一个已被取代的模型。CHECKPOINT 字段已写入 `results/paper_plots/plot_summary.json`。""")
assert old2 in s
s = s.replace(old2, new2, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("DELIVERABLES chi2 table regenerated with v7")
for r in rows: print("  ", r)
print("  checkpoint in artifact:", ps["checkpoint"])
