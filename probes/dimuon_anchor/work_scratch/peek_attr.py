import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
i = plain.find("does not attribute")
print(repr(plain[max(0,i-240):i+120]) if i!=-1 else "NOT FOUND; searching 'attribute'")
if i==-1:
    j = plain.find("attribute it")
    print(repr(plain[max(0,j-260):j+120]))
doc.close()
