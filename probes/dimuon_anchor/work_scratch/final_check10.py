import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "opposite eta slopes 4.1 sigma": "differing at 4.1" in plain,
 "eta attribution withdrawn":     "does not attribute it to the response" in plain,
 "measured anchor precision":     "measured per-cell anchor precision" in plain,
 "condition number 248":          "248" in plain,
 "scaling section":               "How many anchor cells are needed" in plain,
 "two truth routes":              "Two independent truth routes" in plain,
 "benchmark table":               "Rochester-inspired family" in plain,
 "boundary discussion":           "Where this generalises" in plain,
 "no stale": all(plain.count(q)==0 for q in
     ("29/36","S/B = 0.03","0.87","superseded","earlier version","systematically narrow for")),
 "no unresolved refs":            "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
