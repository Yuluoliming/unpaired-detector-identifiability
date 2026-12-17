import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
raw = "".join(p.get_text() for p in doc)
# PDF extraction inserts line breaks; normalise before substring checks
txt = re.sub(r"\s+", " ", raw)
checks = {
    "Z caveat present": "weaker evidence than it appears" in txt,
    "Breit-Wigner+FSR reason": "Breit--Wigner times the QED final-state" in txt or
                               "Breit-Wigner times the QED final-state" in txt,
    "degeneracy stated": "same degeneracy that excludes" in txt,
    "9 of 11": "9 of 11" in txt,
    "no stale 0.984": "0.984" not in txt,
    "no stale 14.3": "14.3" not in txt,
}
for k, v in checks.items():
    print(("  PASS  " if v else "  FAIL  ") + k)
doc.close()
