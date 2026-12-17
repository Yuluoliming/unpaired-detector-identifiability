import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "extra observable section": "What extra observable would recover" in plain,
 "5.5x quoted":              "5.5" in plain,
 "1.0x null result":         "factor 1.0" in plain or "1.0$: nothing" in plain,
 "29.7 mrad":                "29.7" in plain,
 "upper bound stated":       "upper bound" in plain,
 "no unresolved":            "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
