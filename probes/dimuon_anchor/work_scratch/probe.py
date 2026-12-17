import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
raw = "".join(p.get_text() for p in doc)
plain = re.sub(r"\s+", " ", raw)
for probe in ("contributes no", "described OTUS", "29/36", "Earlier drafts"):
    i = plain.find(probe)
    print(f"--- {probe!r} @ {i}")
    if i >= 0:
        print("   ", plain[max(0,i-130):i+200].replace("\n"," "))
doc.close()
