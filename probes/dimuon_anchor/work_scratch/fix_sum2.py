import pathlib
p = pathlib.Path("ENGINEERING_SUMMARY.md")
s = p.read_text(encoding="utf-8")
fixes = 0
old1 = "| 动量标度 | J/ψ 0.034 pp、ψ(2S) 0.031 pp、**Υ(1S) 0.0054 pp**（留出） |"
new1 = "| 动量标度 | J/ψ 0.0006 pp、ψ(2S) 0.0018 pp、**Υ(1S) 0.0075 pp**（留出） |"
if old1 in s: s = s.replace(old1, new1); fixes += 1
old2 = "| 质量分辨率 | 28/36（含真外推） |"
new2 = "| 质量分辨率 | **29/36**（含真外推；`hist_validation.json`，v7） |"
if old2 in s: s = s.replace(old2, new2); fixes += 1
old3 = "| 峰位 | Υ 留出 0.0054 pp |"
new3 = "| 峰位 | Υ 留出 **0.0075 pp**（`peak_position_v7.json`） |"
if old3 in s: s = s.replace(old3, new3); fixes += 1
p.write_text(s, encoding="utf-8", newline="\n")
print(f"summary fixes applied: {fixes}/3")
