import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "Z scale test in paper": "29/36 to 27/36" in plain or "29/36 to 27" in plain,
 "FSR reason stated":     "0.42% below the PDG mass" in plain,
 "delivered is J/psi only": "The delivered model is therefore" in plain,
 "no unresolved":         "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
