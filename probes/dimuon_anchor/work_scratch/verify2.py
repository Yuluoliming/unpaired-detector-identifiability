import pymupdf, json, pathlib
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
txt = "".join(p.get_text() for p in doc)
bud = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/systematics/budget.json").read_text(encoding="utf-8"))
rows = bud.get("rows") or bud.get("entries") or []
print("artifact rows:", len(rows))
missing = []
for r in rows:
    key = str(r.get("source","")).split("(")[0].strip()[:14].lower()
    if key and key not in txt.lower():
        missing.append(r.get("source"))
print("artifact rows MISSING from the PDF:", missing or "none")
checks = {
    "9 of 11 stated": "9 of 11" in txt,
    "Z caveat present": "weaker evidence than it appears" in txt,
    "88% wording": "2.66" in txt and "3.02" in txt,
    "median 1.004-1.023": "1.004" in txt,
    "efficiency 0.17": "0.17" in txt,
    "no stale 0.984": "0.984" not in txt,
    "no unresolved": "??" not in txt,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
