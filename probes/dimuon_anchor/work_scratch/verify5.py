import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
txt = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
# distinctive, number-free phrases: one from the first row, one from the last,
# plus the summary line that only exists because the table is generated.
checks = {
    "first budget row":      "per-slice mass closure scatter" in txt,
    "middle row (ARTA)":     "line-shape model choice" in txt,
    "last budget row":       "mass independence of" in txt,
    "summary line":          "entries measured" in txt,
    "table caption source":  "budget.json so that the table cannot drift" in txt,
    "Z caveat":              "weaker evidence than it appears" in txt,
}
ok = all(checks.values())
for k, v in checks.items(): print(("  PASS  " if v else "  FAIL  ") + k)
print("\nALL PASS" if ok else "\nSOME FAILED")
doc.close()
