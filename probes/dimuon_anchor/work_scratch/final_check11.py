import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "20 pages": doc.page_count == 20,
 "instrument calibration": "The closure instrument, calibrated" in plain,
 "ensemble bias 1.028":    "1.028" in plain,
 "42% of the gap":         "42" in plain,
 "closing subsection":     "What this work establishes" in plain,
 "10% instrument":         "10% instrument" in plain,
 "scaling (measured)":     "measured per-cell anchor precision" in plain,
 "opposite eta slopes":    "differing at 4.1" in plain,
 "benchmark table":        "Rochester-inspired family" in plain,
 "two truth routes":       "Two independent truth routes" in plain,
 "boundary discussion":    "Where this generalises" in plain,
 "no stale": all(plain.count(q)==0 for q in
     ("29/36","S/B = 0.03","0.87","superseded","earlier version")),
 "no unresolved refs":     "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
doc.close()
