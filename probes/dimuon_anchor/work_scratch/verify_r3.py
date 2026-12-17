import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
for q in ("Held-out events, and why the pass count",
          "8 of the 36 slices", "median 2%", "acceptance statistic",
          "30/36", "split_difference.json", "band_stability.json"):
    print(("  PASS  " if q in plain else "  FAIL  ")+q)
print("pages:", doc.page_count, "| unresolved:", "??" in plain,
      "| 'genuinely' left:", plain.count("genuinely"))
doc.close()
