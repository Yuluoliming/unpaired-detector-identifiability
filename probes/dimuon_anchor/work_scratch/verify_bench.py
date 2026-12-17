import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "benchmark section":     "Benchmark against simpler and stronger baselines" in plain,
 "table rows present":    all(x in plain for x in
     ("identity","constant width","anchor lookup","Rochester-inspired family")),
 "71% and 45% quoted":    "71%" in plain and "45%" in plain,
 "lookup 19/19 2/21":     "19/19" in plain or "2/21" in plain,
 "eta dependence noted":  "carries the whole result" in plain,
 "20,559 quoted":         "20,559" in plain,
 "no unresolved refs":    "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
