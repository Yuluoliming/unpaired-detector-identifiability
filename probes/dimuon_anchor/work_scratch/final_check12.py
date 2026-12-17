import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "20 pages":                 doc.page_count == 20,
 "extra observable":         "What extra observable would recover" in plain,
 "1.0x vs 5.5x contrast":    "factor 1.0" in plain and "5.5" in plain,
 "upper bound stated":       "upper bound" in plain,
 "needs no new data":        "does not need is new data" in plain,
 "closing has the route":    "identifies the other" in plain,
 "instrument calibration":   "The closure instrument, calibrated" in plain,
 "measured scaling":         "measured per-cell anchor precision" in plain,
 "opposite eta slopes":      "differing at 4.1" in plain,
 "benchmark table":          "Rochester-inspired family" in plain,
 "no stale": all(plain.count(q)==0 for q in
     ("29/36","S/B = 0.03","0.87","superseded","earlier version")),
 "no unresolved refs":       "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
doc.close()
