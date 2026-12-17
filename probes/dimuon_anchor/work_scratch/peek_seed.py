import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
i = plain.find("training seed is the one")
print(repr(plain[i:i+430]) if i!=-1 else "not found")
doc.close()
