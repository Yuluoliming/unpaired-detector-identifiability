import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
for q in ("29/36", "1.004", "1.009"):
    i = plain.find(q)
    while i != -1:
        print(f"{q}  @ ...{plain[max(0,i-110):i+40]}...")
        i = plain.find(q, i+1)
doc.close()
