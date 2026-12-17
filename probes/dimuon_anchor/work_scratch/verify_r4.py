import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
hist = ["earlier version","earlier draft","Earlier draft","superseded","was wrong"]
print("revision-history phrases:", {q: plain.count(q) for q in hist})
for q in ("condition number 113","96 times","fisher_rank","projection of the response",
          "no null direction","2.0 × 10","fisher"):
    print(("  PASS  " if q in plain else "  FAIL  ")+q)
print("pages:", doc.page_count, "| unresolved:", "??" in plain)
doc.close()
