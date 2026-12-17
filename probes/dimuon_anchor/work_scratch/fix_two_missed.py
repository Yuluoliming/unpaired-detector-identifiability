"""Fix the two sentences the bulk switch missed."""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

FIX = [
    (r"""number. The resulting simulator closes 22 of 36 slices within $10\%$ and 28 at
$2\sigma$, and the paper ends by delimiting""",
     r"""number. The resulting simulator closes 28 of 36 slices within $10\%$ and 30 at
$2\sigma$, and the paper ends by delimiting"""),
    (r"""the median cell
(\texttt{seed\_scatter.json}). The seed is therefore worth about $\pm1$ slice:
smaller than the reference fluctuation's $\pm8$ and smaller than
the $5.5\%$ tail systematic, but not zero, and it is now part of the budget rather
than an assumption.""",
     r"""the median cell
(\texttt{seed\_scatter.json}). The seed is therefore worth $\pm4$ slices:
comparable to the reference fluctuation's $\pm8$ and larger than
the $5.5\%$ tail systematic. It is not a small correction, and the earlier
$\pm1$ estimate came from comparing checkpoints that differed in the $Z$ bins as
well as in the seed."""),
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
