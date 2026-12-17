"""Read the paper end to end, as a reader rather than as an auditor.

The mechanical checks -- 23/23 numbers, 19/19 claims, no unresolved references -- say the
paper is consistent with its artifacts. They say nothing about whether it reads as an
argument. This extracts the PDF and walks its structure: every section and subsection in
order, with the first sentence of each, plus the abstract, so the narrative can be judged
as a sequence rather than as a set of strings.
"""
import re

import pymupdf

doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
full = "\n".join(p.get_text() for p in doc)
flat = re.sub(r"\s+", " ", full)

print(f"pages {doc.page_count}  characters {len(flat):,}\n")

# abstract
i = flat.find("Abstract")
print("=== ABSTRACT ===")
print(flat[i:i + 1500].strip()[:1500], "\n")

# the outline as the reader meets it
print("=== OUTLINE ===")
for line in full.split("\n"):
    t = line.strip()
    if re.match(r"^\d+(\.\d+)?\s+[A-Z]", t) and len(t) < 90:
        print("  " + t)

print("\n=== SECTION OPENINGS ===")
sections = re.findall(r"(\d+(?:\.\d+)?)\s+([A-Z][^.]{5,80})\n(.{40,300}?\.)\s", full)
seen = set()
for num, title, first in sections[:24]:
    key = title[:30]
    if key in seen:
        continue
    seen.add(key)
    print(f"\n  {num} {title.strip()}")
    print(f"     {re.sub(r'\\s+', ' ', first)[:170]}")

print("\n=== WORD COUNT BY SECTION ===")
print(f"  total words {len(flat.split()):,}")
