import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
i = plain.find("61,540")
print("raw repr of the number:", repr(plain[i:i+20]))
print("'61,540,413' present :", "61,540,413" in plain)
print("'eleven scalars' present:", "eleven scalars" in plain)
doc.close()
