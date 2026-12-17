import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "scaling section":      "How many anchor cells are needed" in plain,
 "22 vs 20 quoted":      "22/36 and 20/36" in plain,
 "18 cells disagree":    "18" in plain and "disagree on pass/fail" in plain,
 "which cells matter":   "matters more than how many" in plain,
 "floor explained":      "set by the" in plain and "anchor precision" in plain,
 "no unresolved refs":   "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
