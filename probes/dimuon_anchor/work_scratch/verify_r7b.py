import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
t = re.sub(r"\s+", " ", doc[0].get_text())
print(repr(t[t.find("We quantify the information"):t.find("We quantify the information")+520]))
print("pages:", doc.page_count, "| unresolved:", "??" in t)
doc.close()
