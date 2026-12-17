import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
for q in ("S/B = 0.03", "S/B=0.03", "0.03"):
    i = plain.find(q)
    if i != -1:
        print(f"{q!r} at ...{plain[max(0,i-150):i+120]}...")
doc.close()
