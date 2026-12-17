"""One stale number survived the sweep, and only reading the abstract found it.

The seed dependence of the pass fraction was 29 points on the v17 configuration; on the
delivered one it is 12 (46-58%). The percentage range was updated but this phrase was not,
so the abstract contradicted its own numbers two lines apart. Mechanical audits cannot
catch this: both strings exist, and each is individually consistent with some artifact.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
old = "wrong metric to compare on --- it is seed-dependent to 29 points --- but the"
new = "wrong metric to compare on --- it is seed-dependent to 12 points --- but the"
assert old in s, "phrase not found"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("abstract: 29 -> 12 points")
