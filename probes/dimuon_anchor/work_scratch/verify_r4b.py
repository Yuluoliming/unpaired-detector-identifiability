import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
hist = ["earlier version","earlier draft","Earlier draft","superseded","was wrong","withdrawn"]
print("revision-history:", {q: plain.count(q) for q in hist})
for q in ("condition number 113","96 times","projection of the response","no null direction",
          "Held-out events","22/36","30/36","8 of the 36 slices"):
    print(("  PASS  " if q in plain else "  FAIL  ")+q)
print("pages:", doc.page_count, "| unresolved:", "??" in plain)
doc.close()
