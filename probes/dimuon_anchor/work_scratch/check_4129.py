import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
print("75.22 present:", "75.22" in plain)
i = plain.find("4129")
print("\ncontext of 4129:\n ", plain[max(0,i-260):i+200])
doc.close()
