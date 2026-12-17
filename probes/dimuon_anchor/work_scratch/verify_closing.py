import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
t0 = re.sub(r"\s+", " ", doc[0].get_text())
for q in ("What this work establishes","~10\% instrument","10% instrument",
          "boundary of the observable rather than of the model"):
    print(("  PASS  " if q in plain else "  FAIL  ")+q)
print("abstract has instrument clause:", "intrinsic bias" in t0)
print("pages:", doc.page_count, "| unresolved:", "??" in plain)
doc.close()
