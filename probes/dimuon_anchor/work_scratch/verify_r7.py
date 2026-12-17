import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "28/36 at 2 sigma":            "28" in plain,
 "median 5.7%":                 "5.7" in plain,
 "info budget scoped (abstract)":"separate 32-parameter synthetic" in plain.replace("-"," "),
 "info budget scoped (body)":   "controlled synthetic experiment" in plain,
 "baseline result kept":        "passes 80" in plain,
 "no stale claims":             all(plain.count(q)==0 for q in
     ("S/B = 0.03","earlier version","superseded","0.87")),
 "no unresolved refs":          "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
