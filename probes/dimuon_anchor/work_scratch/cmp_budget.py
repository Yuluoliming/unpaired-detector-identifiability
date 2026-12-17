import json, pathlib, re
R = pathlib.Path(".")
b = json.loads((R/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/systematics/budget.json").read_text(encoding="utf-8"))
rows = b.get("rows") or b.get("entries") or []
print("budget.json rows:", len(rows))
for r in rows:
    print(f"  - {r.get('source','?')[:58]:58s} | {str(r.get('kind',''))[:28]}")
print()
tex = (R/"C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex").read_text(encoding="utf-8")
seg = tex[tex.index(r"\begin{table}"):]
seg = seg[:seg.index(r"\end{table}")]
tex_rows = [l for l in seg.splitlines() if l.count("&") == 2 and "midrule" not in l and "toprule" not in l and "bottomrule" not in l]
print("paper budget table data rows:", len(tex_rows))
for l in tex_rows: print("  -", l.strip()[:100])
