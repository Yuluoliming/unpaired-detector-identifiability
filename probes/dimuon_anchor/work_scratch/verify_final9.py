import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
t = doc[0].get_text()
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
print("abstract has scaling:", "matters more than how many" in t)
print("pages:", doc.page_count, "| unresolved:", "??" in plain)
stale = {q: plain.count(q) for q in ("S/B = 0.03","earlier version","superseded","0.87","29/36")}
print("stale:", stale)
doc.close()
