import pymupdf, re, json, pathlib
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))

STALE = ["29/36","18/24","1.004","1.009","0.87","75%","67%","factor of about 110",
         "S/B = 0.03","earlier version","earlier draft","superseded","was withdrawn",
         "genuinely out-of-sample","invariant to 0.05"]
print("=== stale-content scan ===")
bad = {q: plain.count(q) for q in STALE if plain.count(q)}
print("  " + ("CLEAN" if not bad else str(bad)))

REQ = {
 "1 reconstruction fix":   "round trip to 10" in plain or "round trip to" in plain,
 "2 fisher identifiability": "condition number 113" in plain,
 "3 Z claim scoped":        "not a general impossibility" in plain,
 "4 event-level test":      "level of the event identifier" in plain,
 "5 unified baseline":      "passes 80" in plain,
 "6 error propagation":     "truth-bootstrap error" in plain,
 "7 Methods complete":      "Anchor measurement" in plain and "Sampling unit" in plain,
 "references fixed":        "Howard" in plain and "042003" in plain,
 "no unresolved refs":      "??" not in plain,
}
print("\n=== review-item coverage ===")
for k,v in REQ.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print(f"\npages: {doc.page_count}")
doc.close()

# also confirm the three figures read corrected artifacts
for f in ("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json",
          "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v10_fixedboost.pt",
          "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/figures/paper/fisher_information.png"):
    print(("  present " if pathlib.Path(f).exists() else "  MISSING ")+f)
