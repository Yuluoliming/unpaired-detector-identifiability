import pathlib, json
root = pathlib.Path(".")
hv = json.loads((root/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/hist_validation.json").read_text(encoding="utf-8"))
pp = json.loads((root/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/peak_position_v7.json").read_text(encoding="utf-8"))
R = hv["regions"]; o = hv["overall_primary"]

def row(reg, label, nature):
    v = R[reg]
    return (f"| {label} | {v['n_bins']} | {v['n_pass']} | {v['median_ratio']:.3f} | {nature} |")

p = root/"DELIVERABLES.md"
s = p.read_text(encoding="utf-8")
old = """| J/ψ | 16 | 14 | 0.975 | 样本内 |
| ψ(2S) | 10 | 8 | 0.964 | **留出（插值）** |
| **Υ(1S)** | 10 | **6** | **0.984** | **留出（外推）** |
| 合计 | 36 | **28（78%）** | — | — |"""
new = "\n".join([
    row("jpsi", "J/ψ", "样本内"),
    row("psi2s", "ψ(2S)", "**留出（插值）**"),
    row("ups1s", "**Υ(1S)**", "**留出（外推）**"),
    f"| 合计 | {o['n_bins']} | **{o['n_pass']}（{o['pass_fraction']*100:.0f}%）** | — | — |",
])
assert old in s, "closure table anchor missing"
s = s.replace(old, new, 1)

old2 = """| J/ψ（样本内） | −0.163% | −0.1285% | 0.034 pp |
| **Υ(1S)（外推）** | **−0.147%** | −0.1415% | **0.0054 pp** |"""
new2 = "\n".join([
    f"| J/ψ（样本内） | {pp['jpsi']['sim_shift_pct']:+.3f}% | {pp['jpsi']['data_shift_pct']:+.3f}% | {pp['jpsi']['diff_pp']:.4f} pp |",
    f"| ψ(2S)（留出） | {pp['psi2s']['sim_shift_pct']:+.3f}% | {pp['psi2s']['data_shift_pct']:+.3f}% | {pp['psi2s']['diff_pp']:.4f} pp |",
    f"| **Υ(1S)（外推）** | **{pp['ups1s']['sim_shift_pct']:+.3f}%** | {pp['ups1s']['data_shift_pct']:+.3f}% | **{pp['ups1s']['diff_pp']:.4f} pp** |",
])
assert old2 in s, "peak table anchor missing"
s = s.replace(old2, new2, 1)

s = s.replace("## 2. 已验证的结果（当前代码，可复现）",
              "## 2. 已验证的结果（当前代码，可复现）\n\n"
              "> 本节数字由 `results/ml/hist_validation.json`（checkpoint `neural_response_v7.pt`）"
              "与 `results/ml/peak_position_v7.json` 生成。审计（`AUDIT.md`）发现本节曾长期停留在 "
              "28/36、中位 0.975/0.964/0.984、峰位差 0.034/0.0054 pp，全部为旧版模型的数字。")
p.write_text(s, encoding="utf-8", newline="\n")
print("DELIVERABLES.md 2.1/2.2 regenerated from artifacts")
print(f"  closure: {o['n_pass']}/{o['n_bins']}")
