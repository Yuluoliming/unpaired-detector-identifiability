import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "negative result section":  "No reconstructed-pair observable" in plain,
 "62x below":                "factor 62 below" in plain,
 "1.1x measured":            "1.1" in plain,
 "below-the-pair conclusion":"below the pair" in plain,
 "closing corrected":        "neither is available here" in plain,
 "no stale 5.5 promise":     "between one and five" not in plain,
 "no unresolved":            "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
