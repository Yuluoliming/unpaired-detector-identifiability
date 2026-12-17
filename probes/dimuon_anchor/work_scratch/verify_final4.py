import pymupdf, re, json, pathlib
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "new table numbers":      all(x in plain for x in ("76.8", "76.3", "1571", "1495")),
 "old numbers gone":       ("75.22" not in plain) and ("4129" not in plain.replace("4129 to 4142","")),
 "smearing explanation":   "cut" in plain and "1571" in plain,
 "refuted hypothesis":     "refuted" in plain,
 "independent-truth arm":  "28/36" in plain,
 "rochester section":      "Rochester-type family" in plain,
 "no unresolved refs":     "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
print("\n=== final artifact summary ===")
for f in ("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/samesign_background.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/samesign_verdict.json",
          "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/ext8_assessment.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/rochester_matched.json"):
    d = json.loads(pathlib.Path(f).read_text(encoding="utf-8"))
    print(f"  {f}  ({len(json.dumps(d))} B)")
