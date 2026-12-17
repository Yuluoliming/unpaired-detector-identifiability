import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "instrument section":  "The closure instrument, calibrated" in plain,
 "1.028 quoted":        "1.028" in plain,
 "42% quoted":          "42" in plain and "ensemble" in plain,
 "five cells":          "five" in plain,
 "no unresolved":       "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
