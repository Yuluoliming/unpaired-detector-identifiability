"""Fix the three prose places that still say 22/36 where the delivered number is 28.

The remaining occurrences in the PDF are legitimate: the v10 row of the ablation table
and the prior-truth route. These three are not.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

FIX = [
    (r"""the aggregate: two independent truth routes both give $22/36$.""",
     r"""the aggregate: two independent truth routes give $28/36$ and $22/36$, a
six-slice spread that the paper reports rather than averaging away."""),
    (r"""on the odd half. That model closes $30/36$. The number is \emph{higher} than the $22/36$ obtained on the full sample""",
     r"""on the odd half. That model closes $30/36$. The number is \emph{higher} than the $28/36$ obtained on the full sample"""),
    (r"""not treat $22/36$ or $30/36$ as a result with a precision.""",
     r"""not treat $28/36$ or $30/36$ as a result with a precision."""),
]

applied = 0
for old, new in FIX:
    if old in s:
        s = s.replace(old, new, 1)
        applied += 1
    else:
        print("  MISS:", old.split("\n")[0][:70])
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print(f"applied {applied}/{len(FIX)}")
