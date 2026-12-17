import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "band definition stated":   "the window [0.90,1.10]" in plain or "[0.90,1.10]" in plain,
 "both routes 22/36":        "Both routes close 22/36" in plain,
 "2x2 table":                "30/36" in plain and "24/36" in plain,
 "anchor offset 0.17":       "0.17" in plain,
 "common mode bound":        "0.64" in plain,
 "seeds 22 20 20":           "22, 20 and 20" in plain,
 "no 20/36":                 "20/36" not in plain,
 "no stale": all(plain.count(q)==0 for q in
     ("29/36","S/B = 0.03","0.87","superseded","earlier version")),
 "no unresolved refs":       "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
