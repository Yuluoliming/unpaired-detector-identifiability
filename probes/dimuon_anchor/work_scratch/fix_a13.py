import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ml/01_simulator_validation.md")
s = p.read_text(encoding="utf-8")
old = "**v4 是当前可交付的检查点**（`results/ml/neural_response_v4.pt`）。"
new = ("**v4 曾是当时的检查点，已被取代。** 当前交付的是 "
       "`results/ml/neural_response_v7.pt`（f_tail_max=0.06）：逐桶 **29/36**，"
       "中位比值 J/ψ 1.023 / ψ(2S) 1.009 / 留出 Υ(1S) 1.004（`results/ml/hist_validation.json`）。\n\n"
       "> 审计注：本行原先写的是「v4 是当前可交付的检查点」，而在 v5→v7 之后它已经过期。"
       "上面表中的 30/36 是 v4 的历史数字，保留作为记录，不要引用为当前结果。")
assert old in s, "anchor not found"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("A13 fixed: v4 -> v7")
