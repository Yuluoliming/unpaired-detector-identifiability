import pathlib, re
p = pathlib.Path("ENGINEERING_SUMMARY.md")
s = p.read_text(encoding="utf-8")

# 1) label the scorecard as subjective
s = s.replace("| # | 目标 | 完成度 | 一句话状态 |",
              "| # | 目标 | 完成度（**主观自评，无计算依据**） | 一句话状态 |")

# 2) the stale per-goal block
old = re.search(r"\| 逐桶质量闭合 \| \*\*28/36（78%）\*\*[^\n]*\n", s)
if old:
    s = s.replace(old.group(0),
        "| 逐桶质量闭合 | **29/36（81%）**：J/ψ 13/16 中位 1.023（样本内）、ψ(2S) 9/10 1.009（留出插值）、"
        "**Υ(1S) 7/10 1.004（留出外推）**（`results/ml/hist_validation.json`） |\n")
    print("  per-goal closure line updated")
else:
    print("  WARN: per-goal closure line not found")

# 3) any other 28/36 or 78% left in this file
left = [(i+1, l.strip()) for i, l in enumerate(s.splitlines())
        if "28/36" in l or "0.975" in l or "0.964" in l or "0.0054" in l]
for n, l in left:
    print(f"  still stale @{n}: {l[:88]}")

# 4) note at the top
s = s.replace("## 1. 一页结论（Loop 第 3 轮 · MG5+Pythia 就位）",
              "## 1. 一页结论（Loop 第 3 轮 · MG5+Pythia 就位）\n\n"
              "> 审计（`AUDIT.md`）发现本表的完成度百分比**没有任何计算依据，属主观自评**；"
              "所有可核对的数字均已改为从制品读取，百分比保留但明确标注为主观。")
p.write_text(s, encoding="utf-8", newline="\n")
print("ENGINEERING_SUMMARY updated")
