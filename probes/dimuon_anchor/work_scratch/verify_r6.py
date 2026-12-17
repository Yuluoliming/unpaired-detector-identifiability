import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "abstract reframed":        "not to win the comparison" in plain,
 "baseline wins stated":     "passes 80" in plain and "network's 50" in plain,
 "matched bootstrap quoted": "30" in plain and "93" in plain,
 "old 75/67 claim gone":     "75\\%" not in plain and "67\\%" not in plain,
 "no '110' loss claim":      "factor of about 110" not in plain,
 "no stale S/B":             "S/B = 0.03" not in plain,
 "no revision history":      all(plain.count(q)==0 for q in
     ("earlier version","earlier draft","superseded","was withdrawn")),
 "no unresolved refs":       "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
