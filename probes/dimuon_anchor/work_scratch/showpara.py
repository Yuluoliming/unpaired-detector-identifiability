import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
raw = "".join(p.get_text() for p in doc)
txt = re.sub(r"\s+", " ", raw)
i = txt.find("0.141")
print(repr(txt[i-260:i+520]))
doc.close()
