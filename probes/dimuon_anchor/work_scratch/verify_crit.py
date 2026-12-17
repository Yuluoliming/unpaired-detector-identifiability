import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "criterion section": "Where resonance anchoring stops" in plain,
 "3.09 stated":       "3.09" in plain,
 "table caption":     "usable as a resolution anchor" in plain,
 "range 3.5-40":      "3.5" in plain and "40" in plain,
 "no unresolved":     "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
