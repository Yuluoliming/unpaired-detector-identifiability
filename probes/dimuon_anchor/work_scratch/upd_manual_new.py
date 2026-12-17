import pathlib
p = pathlib.Path("MANUAL.md")
s = p.read_text(encoding="utf-8")
old = "| 6 | 尾部不是从数据学的 |"
add = """| 2 | 同号对未抽取 | **已解决**：抽出 **54,051,396** 个同号对（`work/datasets/dimuon_pairs_ss_v1`，14 分片，195 s）。用它替掉常数项后，Z 窗信号占比从 **75.22%** 变到 **75.17%**（差 0.049%），S/B 3.04→3.03 —— **信号占比对背景模型不敏感**，这是可引用的结论 | `results/ml/samesign_background.json`、`samesign_verdict.json` |
| 7 | 连续谱模板不足 | **已诊断**：χ²/ndf≈4100 **不是模型错**，是模板泊松噪声。107,194 对摊到 84 bin = 2.8% 噪声 vs 数据 0.05%，预期 χ² 约 **5039**，实测 4129 —— 同量级。加产到 150 万事例后预期降到约 438 | `results/ml/samesign_verdict.json` |
| 5 | 独立真值臂没进论文 | **已解决**：跑出真实制品 **28/36**（`v8c_prior_rw/`），并写进论文 §2.10。失败模式不同——高 |η| 系统性偏窄（0.68–0.82），指向响应的 η 斜率是约束最弱的方向 | `results/ml/v8c_prior_rw/hist_validation.json` |
| 6 | 尾部不是从数据学的 |"""
assert old in s
s = s.replace(old, add, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("MANUAL.md updated: #2, #5 solved; #7 diagnosed")
