import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "no stale 29/36":            "29/36" not in plain and "29 of 36" not in plain,
 "no stale 18/24":            "18/24" not in plain and "18 of the 24" not in plain,
 "no stale 1.004/1.009":      "1.004" not in plain and "1.009" not in plain,
 "caveat present":            "superseded inverse boost" in plain,
 "corrected total":           "22" in plain,
 "boostfix section":          "The pseudo-truth construction, and the defect" in plain,
 "Z softened":                "not a general impossibility" in plain,
 "references fixed":          "Howard" in plain and "042003" in plain,
 "no unresolved":             "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
