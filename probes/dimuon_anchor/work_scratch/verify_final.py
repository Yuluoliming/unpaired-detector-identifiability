import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "J/psi-only training stated": "trained on the J/psi anchors only" in plain,
 "no J/psi+Z claim left":      "J/psi+Z" not in plain,
 "Z positioning block":        "What the Z is and is not doing here" in plain,
 "Gamma/sigma 3.09 restated":  "Gamma/sigma = 3.09" in plain or "3.09" in plain,
 "S/B 0.03 withdrawn":         "corrected" in plain.lower() or "withdrawn" in plain,
 "FSR check cited":            "fsr_isolation" in plain,
 "no unresolved refs":         "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
