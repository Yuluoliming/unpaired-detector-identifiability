import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
i = plain.find("absorbs 88")
print("context:")
print(" ", plain[max(0,i-220):i+240])
print()
print("  withdrawn marker present:",
      "is itself withdrawn" in plain or "withdrawn" in plain[max(0,i):i+400])
doc.close()
