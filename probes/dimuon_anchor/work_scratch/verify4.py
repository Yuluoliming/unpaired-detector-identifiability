import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
raw = "".join(p.get_text() for p in doc)
# the lineno package injects standalone line numbers into the text stream;
# strip them together with whitespace before any substring check.
txt = re.sub(r"(?<=\s)\d{1,3}(?=\s)", " ", raw)
txt = re.sub(r"\s+", " ", txt)
checks = {
    "Z caveat present": "weaker evidence than it appears" in txt,
    "reason (BW x FSR)": "Breit–Wigner times the QED final-state" in txt,
    "degeneracy stated": "same degeneracy that excludes" in txt,
    "9 of 11": "9 of 11" in txt,
    "closure median 1.004": "1.004" in txt,
    "efficiency 0.17": "0.17" in txt,
    "no stale 0.984": "0.984" not in txt,
    "no stale 14.3": "14.3" not in txt,
    "no stale 603,520": "603,520" not in txt,
    "no unresolved refs": "??" not in txt,
}
ok = True
for k, v in checks.items():
    ok &= v
    print(("  PASS  " if v else "  FAIL  ") + k)
print("\nALL PASS" if ok else "\nSOME FAILED", "| pages:", doc.page_count)
doc.close()
