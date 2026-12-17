import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "no 0.05% invariant claim": "invariant to 0.05" not in plain,
 "half a percentage point":  "half a percentage point" in plain,
 "fisher figure in place":   "99.6" in plain and "azimuthal smearing" in plain,
 "no 0.87% identifiability":"0.87" not in plain,
 "no S/B=0.03 claim":        "S/B = 0.03" not in plain and "S/B=0.03" not in plain,
 "22/36 present":            "22/36" in plain,
 "revision history clear":   all(plain.count(q)==0 for q in
     ("earlier version","earlier draft","superseded","was withdrawn")),
 "no unresolved refs":       "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
