"""Reverse outlining: print the first sentence of every subsection.

The skill's test is whether a reader can recover the paper's thesis from the
subsection openings alone. Anything that starts mid-thought is flagged.

Run:  python work/reverse_outline.py
"""
import re
import pathlib

s = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex").read_text(encoding="utf-8")
parts = re.split(r"^\\subsection\{([^}]*)\}", s, flags=re.M)
# parts[0] = preamble, then title, body, title, body ...
rows = []
for i in range(1, len(parts), 2):
    title = parts[i]
    body = parts[i + 1]
    body = re.sub(r"\\label\{[^}]*\}", "", body).strip()
    # first paragraph, first sentence
    para = body.split("\n\n")[0].replace("\n", " ")
    para = re.sub(r"\s+", " ", para).strip()
    m = re.match(r"(.{40,240}?[.!?])(\s|$)", para)
    first = m.group(1) if m else para[:200]
    rows.append((title, first))

print(f"{len(rows)} subsections\n")
for t, f in rows:
    print(f"## {t}")
    print(f"   {f}\n")
