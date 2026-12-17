"""Report the benchmark's seed spread: the continuous metric is stable, the pass
fraction is not.

Three seeds give, out of sample,

    pass     42% .. 71%          (29-point spread)
    mean log^2  0.1002 .. 0.1124 (12% spread)

while the analytic family sits at 76% and 0.0179. The family is 5.6x better on the
continuous metric even against the network's best seed, so the ordering is robust --
but the pass fraction is not, and the abstract's "76% against 70%" reads like a
measurement when it is one draw from a 42-71% range.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

FIX = [
    (r"""twelve $J/\psi$ anchors, a five-parameter Rochester-form family passes $76\%$ of
held-out slices while a $20{,}559$-parameter conditional density network passes
$70\%$. The family also has a seven times smaller mean squared log-ratio, because the
cells the network misses are missed by larger margins.""",
     r"""twelve $J/\psi$ anchors, a five-parameter Rochester-form family passes $76\%$ of
held-out slices while a $20{,}559$-parameter conditional density network passes
between $42\%$ and $71\%$ depending on the training seed. The pass fraction is the
wrong metric to compare on --- it is seed-dependent to 29 points --- but the
continuous loss is not: the family's mean squared log-ratio is $0.018$ against the
network's $0.100$--$0.112$ across seeds, a factor $5.6$ even against the network's
best draw."""),

    (r"""metric in the table: $76\%$ against $70\%$ held out, median $|\log|$ $0.054$
against $0.073$, and mean $\log^2$ $0.0179$ against $0.1223$. The pass fractions are
now within six points, but the continuous losses are not close: the network's error is
seven times larger because the cells it fails are failed by much wider margins.""",
     r"""metric in the table: $76\%$ against $42$--$71\%$ held out, median $|\log|$
$0.054$ against $0.070$--$0.113$, and mean $\log^2$ $0.0179$ against
$0.100$--$0.112$. The ranges are three training seeds of the network; the analytic
family is a deterministic fit and has none (\texttt{benchmark\_seed\_robustness.json}).
The pass fraction spans 29 points across the seeds while the mean $\log^2$ spans 12\%,
so the ordering has to be read off the continuous loss: the family is $5.6$ times
better even against the network's best seed. Reporting the pass fraction alone would
have made an unstable quantity look like a measurement."""),
]

applied = 0
for old, new in FIX:
    if old in s:
        s = s.replace(old, new, 1)
        applied += 1
    else:
        print("  MISS:", old.split("\n")[0][:70])

p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print(f"applied {applied}/{len(FIX)} benchmark-robustness edits")
