import pymupdf, re

doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
arrow = chr(0x2191)
checks = {
    f"page count {doc.page_count} >= 20": doc.page_count >= 20,
    "no unresolved refs": "??" not in plain,
    "no stale claims": all(plain.count(q) == 0 for q in
        ("29/36", "S/B = 0.03", "0.87", "superseded", "bit-identical")),
    "narrative structure": all(q in plain for q in
        ("Scope and conventions", "Measurement setup",
         "What the resonance anchors constrain", "How much information is needed",
         "What limits the measurement", "Where the calibration stops")),
    "cell/slice defined": "A cell is one kinematic bin" in plain,
    "metric arrows in table": arrow in plain,
}
for k, v in checks.items():
    print(("  PASS  " if v else "  FAIL  ") + k)
doc.close()
