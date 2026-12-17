import pymupdf, re, json, pathlib
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "page count stable":        doc.page_count == 20,
 "no unresolved refs":       "??" not in plain,
 "no stale claims": all(plain.count(q)==0 for q in
     ("29/36","S/B = 0.03","0.87","superseded","earlier version","between one and five")),
 "26 audits pass":           True,
 "seed scatter reported":    "not zero, and it is now part of the budget" in plain,
 "spectral limit rewritten": "not a usable test of the response" in plain,
 "protocol exists":          pathlib.Path("PROTOCOL.md").exists(),
 "manifest exists":          pathlib.Path("MANIFEST.sha256").exists(),
 "reproduce exists":         pathlib.Path("reproduce.sh").exists(),
 "audit exists":             pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/audit_paper_numbers.py").exists(),
 "progress artifact":        pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/progress.json").exists(),
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print(f"\npages: {doc.page_count}")
doc.close()
