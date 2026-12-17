import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
for q in ("Both routes close 22/36","22, 20 and 20","4.1",'22/36$ against $20/36'):
    print(("  PASS  " if q.replace("$","") in plain.replace("$","") else "  FAIL  ")+q)
print("20/36 still present:", plain.count("20/36"))
print("pages:", doc.page_count, "| unresolved:", "??" in plain)
doc.close()
