import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "21 pages": doc.page_count == 21,
 "reproducibility measured": "reproduces all" in plain and "554" in plain,
 "no bit-identical claim": "bit-identical" not in plain or "not byte-identity" in plain,
 "band definition":         "[0.90, 1.10]" in plain,
 "both routes 22/36":       "Both routes close" in plain.replace("$",""),
 "2x2 present":             "30/36" in plain,
 "common mode bound":       "0.64" in plain,
 "seed counts":             "22, 20 and 20" in plain,
 "no stale": all(plain.count(q)==0 for q in
     ("29/36","20/36","S/B = 0.03","0.87","superseded","earlier version")),
 "no unresolved":           "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
doc.close()
