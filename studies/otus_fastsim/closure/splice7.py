
import io, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
rep = os.path.join(ROOT, "docs", "T8a-r3_REPORT.md")
sec = os.path.join(ROOT, "work", "closure", "sec7.md")
txt = open(rep, encoding="utf-8").read()
new = open(sec, encoding="utf-8").read().rstrip() + "\n"
i = txt.index("### 7.1 M0")
j = txt.index("## 8 Y8")
old = txt[i:j]
assert "（待填。）" in old, old[:200]
out = txt[:i] + new + "\n" + txt[j:]
open(rep, "w", encoding="utf-8").write(out)
print("report chars", len(out), "old block", len(old))
