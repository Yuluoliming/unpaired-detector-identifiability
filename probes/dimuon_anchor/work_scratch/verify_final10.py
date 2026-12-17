import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
t = re.sub(r"\s+", " ", doc[0].get_text())
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
print("abstract scaling sentence:", "matters more than how many" in t)
print("pages:", doc.page_count, "| unresolved:", "??" in plain)
doc.close()
