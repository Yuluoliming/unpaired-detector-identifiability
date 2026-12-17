import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
stale = {q: plain.count(q) for q in
         ("S/B = 0.03","S/B=0.03","0.87","invariant to 0.05","earlier version","superseded")}
print("stale:", stale)
for q in ("99.6","half a percentage point","22/36","condition number 113","Held-out events",
          "projection of the response"):
    print(("  PASS  " if q in plain else "  FAIL  ")+q)
print("pages:", doc.page_count, "| unresolved:", "??" in plain)
doc.close()
