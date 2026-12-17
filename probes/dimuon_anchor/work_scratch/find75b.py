import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
idxs = [m.start() for m in re.finditer(re.escape("75%"), plain)]
print("occurrences:", len(idxs))
for i in idxs:
    print("  ...", repr(plain[max(0,i-90):i+30]))
doc.close()
