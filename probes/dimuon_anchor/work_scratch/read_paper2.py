"""Read the paper end to end, as a reader rather than as an auditor.

The mechanical checks say the paper is consistent with its artifacts. They say nothing
about whether it reads as an argument. This walks the structure in order with each
section's opening claim, and prints the abstract.
"""
import re

import pymupdf

doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
full = "\n".join(p.get_text() for p in doc)
flat = re.sub(r"\s+", " ", full)

print(f"pages {doc.page_count}   characters {len(flat):,}   words {len(flat.split()):,}\n")

i = flat.find("Abstract")
print("=== ABSTRACT ===")
print(flat[i:i + 1200].strip() + "\n")

print("=== OUTLINE ===")
for line in full.split("\n"):
    t = line.strip()
    if re.match(r"^\d+(\.\d+)?\s+[A-Z]", t) and len(t) < 90:
        print("  " + t)

print("\n=== SECTION OPENINGS ===")
pat = re.compile(r"(\d+(?:\.\d+)?)\s+([A-Z][^.\n]{5,80})\n(.{40,300}?\.)\s")
seen = set()
for num, title, first in pat.findall(full)[:30]:
    key = title[:30]
    if key in seen:
        continue
    seen.add(key)
    body = re.sub(r"\s+", " ", first)
    print("\n  " + num + " " + title.strip())
    print("     " + body[:170])
