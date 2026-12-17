import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
for q in ("S/B = 0.03","S/B=0.03","invariant to 0.05","earlier version","superseded"):
    print(f"  {'absent ' if plain.count(q)==0 else 'PRESENT'} {q!r} x{plain.count(q)}")
for q in ("99.6","half a percentage point","22/36","condition number 113","Held-out events"):
    print(("  PASS  " if q in plain else "  FAIL  ")+q)
print("pages:", doc.page_count, "| unresolved:", "??" in plain)
doc.close()
