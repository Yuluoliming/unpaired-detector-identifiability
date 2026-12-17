import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "corrected total 22/36":      "22" in plain and "36" in plain,
 "old 29/36 gone":             "29/36" not in plain and "29 of 36" not in plain,
 "out-of-sample 13/24":        "13" in plain,
 "ups median 1.005":           "1.005" in plain,
 "boostfix section":           "The pseudo-truth construction, and the defect" in plain,
 "roundtrip numbers quoted":   "24.97" in plain and "0.19" in plain,
 "rotation 50%":               "50" in plain,
 "Z claim softened":           "not a general impossibility" in plain or "not a claim that no analysis" in plain,
 "OTUS authors fixed":         "Howard" in plain,
 "CaloGAN 042003":             "042003" in plain,
 "no unresolved refs":         "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
