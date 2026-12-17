import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
stale = {q: plain.count(q) for q in ("29/36","29 of 36","18/24","1.004","1.009","1.023")}
print("stale counts:", stale)
ok = all(v == 0 for v in stale.values())
checks = {
 "all stale numbers gone": ok,
 "corrected total quoted": "22/36" in plain,
 "out-of-sample 13/24":    "13/24" in plain,
 "boostfix section":       "The pseudo-truth construction, and the defect" in plain,
 "caveats present":        "superseded inverse boost" in plain,
 "Z claim softened":       "not a general impossibility" in plain,
 "refs fixed":             "Howard" in plain and "042003" in plain,
 "no unresolved refs":     "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
