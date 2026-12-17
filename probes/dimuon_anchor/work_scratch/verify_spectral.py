import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "broken sentence gone": "that The sample is simply" not in plain,
 "factor 18 stated":     "factor 18" in plain or "factor $18$" in plain,
 "vacuous by construction": "vacuous" in plain,
 "observable not model": "not about the model" in plain,
 "no unresolved":        "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
