import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "dataset + 11 scalars":        "61,540,413" in plain and "eleven scalars" in plain,
 "no isolation/trigger stated": "No isolation, no trigger selection" in plain,
 "binning definition":          "mean muon quantities" in plain,
 "loss with W_mu":              "W" in plain and "1500" in plain,
 "network parameterisation":    "20,559" in plain,
 "pseudo-truth construction":   "boosted into the pair rest frame" in plain,
 "uncertainty propagation":     "truth-bootstrap error" in plain,
 "sampling unit = event":       "level of the event identifier" in plain,
 "baseline named":              "Rochester-inspired" in plain or "Rochester" in plain,
 "reproducibility":             "bit-identical" in plain,
 "no unresolved refs":          "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
