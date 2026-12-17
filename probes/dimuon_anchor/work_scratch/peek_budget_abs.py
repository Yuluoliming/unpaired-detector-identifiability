import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
t = re.sub(r"\s+", " ", doc[0].get_text())
i = t.find("information requirement")
print(repr(t[max(0,i-200):i+420]))
doc.close()
