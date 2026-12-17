import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "frozen-testset claim updated": "selection replayed on in-sample only" in plain,
 "no stale 'not yet defined'":   "not yet defined" not in plain,
 "88% claim removed":            "absorbs 88" not in plain,
 "Rochester subsection present": "Comparison with an analytic Rochester-type family" in plain,
 "matched numbers quoted":       "16/20" in plain and "14/20" in plain,
 "capacity argument":            "twenty-thousand-parameter" in plain,
 "no unresolved refs":           "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
