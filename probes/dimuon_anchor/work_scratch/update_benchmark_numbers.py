"""Update the benchmark numbers after unifying the pass band.

The benchmark was counted with the log band; the paper declares the absolute band.
Recounted under the declared band:

    five-parameter family   15/21 (71%) -> 16/21 (76%)
    network                  9/20 (45%) -> 10/20 (50%)

The ordering does not change; both headline numbers do. Every place that quotes them
is updated here.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

FIX = [
    # abstract
    (r"""twelve $J/\psi$ anchors, a five-parameter Rochester-form family passes $71\%$ of
held-out slices while a $20{,}559$-parameter conditional density network passes
$45\%$.""",
     r"""twelve $J/\psi$ anchors, a five-parameter Rochester-form family passes $76\%$ of
held-out slices while a $20{,}559$-parameter conditional density network passes
$50\%$."""),

    # benchmark subsection: the three-number sentence
    (r"""metric in the table: $71\%$ against $45\%$ held out, median $|\log|$ $0.054$
against $0.108$, and mean $\log^2$ $0.0179$ against $0.0214$.""",
     r"""metric in the table: $76\%$ against $50\%$ held out, median $|\log|$ $0.054$
against $0.108$, and mean $\log^2$ $0.0179$ against $0.0214$."""),
]

applied = 0
for old, new in FIX:
    if old in s:
        s = s.replace(old, new, 1)
        applied += 1
    else:
        print("  MISS:", old.split("\n")[0][:70])

p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print(f"applied {applied}/{len(FIX)} benchmark-number edits")
