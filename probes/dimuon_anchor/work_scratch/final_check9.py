import pymupdf, re, json, pathlib
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "19 pages": doc.page_count == 19,
 "no unresolved": "??" not in plain,
 "two truth routes": "Two independent truth routes" in plain,
 "22 vs 20": "22/36 and 20/36" in plain,
 "scaling section": "How many anchor cells are needed" in plain,
 "which cells matter": "matters more than how many" in plain,
 "boundary discussion": "Where this generalises, and where it stops" in plain,
 "benchmark table": "Rochester-inspired family" in plain,
 "no stale": all(plain.count(q)==0 for q in ("29/36","S/B = 0.03","0.87","superseded","earlier version")),
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
doc.close()
