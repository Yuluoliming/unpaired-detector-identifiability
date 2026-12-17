import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
for probe in ("rather than of the model","observable rather than","What would change the last statement"):
    i = plain.find(probe)
    print(f"{probe!r}: {'FOUND' if i!=-1 else 'missing'}")
    if i!=-1: print("   ", repr(plain[max(0,i-160):i+90]))
doc.close()
