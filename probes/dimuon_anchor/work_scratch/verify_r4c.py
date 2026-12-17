import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
print("revision-history:", {q: plain.count(q) for q in
      ("earlier version","earlier draft","Earlier draft","superseded","was withdrawn","was wrong")})
for q in ("condition number 113","76.5","Held-out events","22/36","8 of the 36 slices",
          "projection of the response"):
    print(("  PASS  " if q in plain else "  FAIL  ")+q)
print("pages:", doc.page_count, "| unresolved:", "??" in plain)
doc.close()
