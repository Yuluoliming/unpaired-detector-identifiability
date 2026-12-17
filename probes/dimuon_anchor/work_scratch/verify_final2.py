import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
probes = ["anchors only", "isolation.json", "What the Z is and is not",
          "three times the resolution", "0.02\\% agreement", "0.02% agreement",
          "not a calibration source", "boundary"]
for q in probes:
    print(f"  {'FOUND   ' if q in plain else 'absent  '} {q}")
i = plain.find("anchors only")
print("\ncontext around 'anchors only':")
print(" ", plain[max(0,i-170):i+60].replace("\u2014","--"))
j = plain.find("is not doing here")
print("\ncontext around the Z block:")
print(" ", plain[j:j+240])
doc.close()
