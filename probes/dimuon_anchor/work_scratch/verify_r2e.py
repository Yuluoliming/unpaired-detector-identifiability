import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "").join(p.get_text() for p in doc) if False else re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
stale = {q: plain.count(q) for q in ("29/36","18/24","75\\%","67\\%","1.004","1.009","factor of about 110")}
print("stale:", stale)
print("pages:", doc.page_count, "| unresolved:", "??" in plain)
print("caveat count:", plain.count("superseded inverse boost"))
doc.close()
