import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "20 pages":              doc.page_count == 20,
 "negative result":       "No reconstructed-pair observable" in plain,
 "three constructions":   "1.0" in plain and "1.1" in plain and "5.5" in plain,
 "62x":                   "factor 62 below" in plain,
 "below-the-pair":        "below the pair" in plain,
 "instrument":            "The closure instrument, calibrated" in plain,
 "scaling":               "measured per-cell anchor precision" in plain,
 "eta slopes":            "differing at 4.1" in plain,
 "benchmark":             "Rochester-inspired family" in plain,
 "no stale": all(plain.count(q)==0 for q in
     ("29/36","S/B = 0.03","0.87","superseded","earlier version","between one and five")),
 "no unresolved":         "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
doc.close()
