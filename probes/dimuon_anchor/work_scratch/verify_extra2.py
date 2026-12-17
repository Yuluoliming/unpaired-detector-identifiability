import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
for q in ("No reconstructed-pair observable recovers",
          "factor 62 below","1.6","5.5","track segments or hits"):
    print(("  PASS  " if q in plain else "  FAIL  ")+q)
print("pages:", doc.page_count, "| unresolved:", "??" in plain)
doc.close()
