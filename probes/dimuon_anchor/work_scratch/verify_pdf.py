import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
txt = "".join(p.get_text() for p in doc)
checks = {
    "680,610 pairs": "680,610" in txt,
    "Z KS 0.032": "0.032" in txt,
    "muon KS 0.141": "0.141" in txt,
    "J/psi KS 0.99": "0.99" in txt,
    "25.6 GeV": "25.6" in txt,
    "no 14.3 left": "14.3" not in txt,
    "no 603,520 left": "603,520" not in txt,
    "no 0.043 left": "0.043" not in txt,
    "no 0.170 left": "0.170" not in txt,
    "1.172": "1.172" in txt,
    "efficiency measured row": "0.17" in txt and "not applied inside" in txt,
    "quarkonia closure measured": "0.85" in txt,
}
for k, v in checks.items():
    print(("  PASS  " if v else "  FAIL  ") + k)
print("\npages:", doc.page_count)
bad = [i+1 for i,p in enumerate(doc) if "??" in p.get_text()]
print("pages with '??':", bad or "none")
doc.close()
