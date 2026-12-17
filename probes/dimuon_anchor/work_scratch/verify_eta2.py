import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
checks = {
 "opposite slopes measured": "differing at 4.1" in plain.replace("\n"," "),
 "eta attribution rejected": "does not attribute it to the response" in plain,
 "no stale eta claim":       "systematically narrow for" not in plain,
 "no stale constrains least":"constrains least well" not in plain,
 "no unresolved":            "??" not in plain,
}
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
print("pages:", doc.page_count)
doc.close()
