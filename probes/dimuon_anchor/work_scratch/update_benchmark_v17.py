"""Update the benchmark numbers after switching the network row to v17.

    five-parameter family   16/21 (76%)   unchanged, it is analytic
    network                 10/20 (50%) -> 14/20 (70%)
    median |log|             0.108 -> 0.073
    mean log^2               0.0214 -> 0.1223

The network's pass fraction improves a lot, so the gap narrows from 26 points to 6.
But its mean log-squared is 6.8x the family's, because the cells it misses are missed
by much larger margins. The family still wins every column.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

FIX = [
    (r"""twelve $J/\psi$ anchors, a five-parameter Rochester-form family passes $76\%$ of
held-out slices while a $20{,}559$-parameter conditional density network passes
$50\%$.""",
     r"""twelve $J/\psi$ anchors, a five-parameter Rochester-form family passes $76\%$ of
held-out slices while a $20{,}559$-parameter conditional density network passes
$70\%$. The family also has a seven times smaller mean squared log-ratio, because the
cells the network misses are missed by larger margins."""),

    (r"""metric in the table: $76\%$ against $50\%$ held out, median $|\log|$ $0.054$
against $0.108$, and mean $\log^2$ $0.0179$ against $0.0214$.""",
     r"""metric in the table: $76\%$ against $70\%$ held out, median $|\log|$ $0.054$
against $0.073$, and mean $\log^2$ $0.0179$ against $0.1223$. The pass fractions are
now within six points, but the continuous losses are not close: the network's error is
seven times larger because the cells it fails are failed by much wider margins."""),

    (r"""The pass fractions are
now within six points, but the continuous losses are not close: the network's error is
seven times larger because the cells it fails are failed by much wider margins.""",
     r"""The pass fractions are
now within six points, but the continuous losses are not close: the network's error is
seven times larger because the cells it fails are failed by much wider margins."""),
]

applied = 0
for old, new in FIX:
    if old in s:
        s = s.replace(old, new, 1)
        applied += 1
    else:
        print("  MISS:", old.split("\n")[0][:70])

p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print(f"applied {applied}/{len(FIX)} benchmark updates")
