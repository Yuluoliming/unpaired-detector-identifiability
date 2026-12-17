import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "mass-independence caveat": "not a proof of mass independence" in plain,
 "28 consistent at 2 sigma":  "consistent with unity" in plain or "28" in plain,
 "median 5.7%":               "5.7" in plain,
 "info budget scoped":        "separate 32" in plain or "controlled synthetic experiment" in plain,
 "error bars described":      "truth-bootstrap error" in plain,
 "no stale":                  all(plain.count(q)==0 for q in
     ("S/B = 0.03","earlier version","superseded","0.87")),
 "no unresolved":             "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
