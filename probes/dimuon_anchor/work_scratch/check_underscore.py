import pymupdf
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
for page in doc:
    hits = page.search_for("split_difference")
    if hits:
        print(f"  found on page {page.number+1}: {len(hits)} hit(s) -> the underscore IS rendered")
        break
else:
    hits2 = [p.number+1 for p in doc if p.search_for("split")]
    print("  no exact underscore match; pages with 'split':", hits2[:5])
doc.close()
