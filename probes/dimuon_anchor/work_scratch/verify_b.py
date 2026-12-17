import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
raw = "".join(p.get_text() for p in doc)
plain = re.sub(r"\s+", " ", raw)
nonum = re.sub(r"\s+", " ", re.sub(r"(?<=\s)\d{1,3}(?=\s)", " ", raw))
def has(s): return s in plain or s in nonum
checks = {
    "boundary section":      has("What the mass peak can and cannot identify"),
    "factor 2.0 stated":     has("factor of 2.0") or has("factor of two"),
    "0.87%":                 has("0.87%"),
    "36.3 / 36.6 MeV":       has("36.3") and has("36.6"),
    "scope table":           has("frozen test set"),
    "not yet defined":       has("not yet defined"),
    "no unresolved":         "??" not in plain,
    "pages":                 doc.page_count,
}
for k,v in checks.items(): print(f"  {k}: {v}")
doc.close()
