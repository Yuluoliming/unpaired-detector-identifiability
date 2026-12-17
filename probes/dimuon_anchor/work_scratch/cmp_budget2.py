import json, pathlib
R = pathlib.Path(".")
b = json.loads((R/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/systematics/budget.json").read_text(encoding="utf-8"))
rows = b.get("rows") or b.get("entries") or []
tex = (R/"C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex").read_text(encoding="utf-8")
i = tex.index(r"source & size & status")
seg = tex[i:]
seg = seg[:seg.index(r"\end{tabular}")]
tex_rows = [l.strip() for l in seg.splitlines() if l.count("&") == 2
            and not any(k in l for k in ("midrule", "toprule", "bottomrule", "source &"))]
print(f"budget.json: {len(rows)} rows | paper table: {len(tex_rows)} rows\n")
print("%-52s %-24s" % ("ARTIFACT", "PAPER-ROW-PRESENT?"))
for r in rows:
    src = str(r.get("source", ""))
    key = src.split("(")[0].strip().lower()[:22]
    hit = any(key in t.lower() for t in tex_rows)
    print("  %-50s %s" % (src[:50], "yes" if hit else "*** NO ***"))
print()
print("paper rows not matching any artifact row:")
for t in tex_rows:
    lab = t.split("&")[0].strip().lower()[:22]
    if not any(lab in str(r.get("source", "")).lower() for r in rows):
        print("   *** ORPHAN ***", t[:95])
