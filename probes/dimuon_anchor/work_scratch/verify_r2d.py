import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
stale = {q: plain.count(q) for q in ("29/36","29 of 36","18/24","1.004","1.009","1.023","75%")}
print("stale:", stale)
print("22 of 36:", "22 of 36" in plain, "| 22/36:", "22/36" in plain)
print("pages:", doc.page_count, "| unresolved:", "??" in plain)
doc.close()
