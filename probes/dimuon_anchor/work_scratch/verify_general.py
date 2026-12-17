import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
for q in ("Where this generalises, and where it stops",
          "boundary of the method is therefore not the model",
          "no narrow resonance at all",
          "cells that span"):
    print(("  PASS  " if q in plain else "  FAIL  ")+q)
print("pages:", doc.page_count, "| unresolved:", "??" in plain)
doc.close()
