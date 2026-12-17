"""The benchmark paragraph still quotes the v17 network and its 42-71% seed range.

On the delivered configuration the network passes 11/20 (55%), and across three seeds the
pass fraction spans 46-58% rather than 42-71%. The family is unchanged at 76% with mean
log^2 0.0179, so the family's advantage is 5.4x rather than 5.6x.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

FIX = [
    (r"""held-out slices while a $20{,}559$-parameter conditional density network passes
between $42\%$ and $71\%$ depending on the training seed.""",
     r"""held-out slices while a $20{,}559$-parameter conditional density network passes
between $46\%$ and $58\%$ depending on the training seed."""),
    (r"""continuous loss is not: the family's mean squared log-ratio is $0.018$ against the
network's $0.100$--$0.112$ across seeds, a factor $5.6$ even against the network's
best draw.""",
     r"""continuous loss is not: the family's mean squared log-ratio is $0.018$ against the
network's $0.097$--$0.123$ across seeds, a factor $5.4$ even against the network's
best draw."""),
    (r"""metric in the table: $76\%$ against $42$--$71\%$ held out, median $|\log|$
$0.054$ against $0.070$--$0.113$, and mean $\log^2$ $0.0179$ against
$0.100$--$0.112$.""",
     r"""metric in the table: $76\%$ against $46$--$58\%$ held out, median $|\log|$
$0.054$ against $0.085$--$0.089$, and mean $\log^2$ $0.0179$ against
$0.097$--$0.123$."""),
    (r"""pass fraction spans 29 points across the seeds while the mean $\log^2$ spans 12\%,
so the ordering has to be read off the continuous loss: the family is $5.6$ times
better even against the network's best seed.""",
     r"""pass fraction spans 12 points across the seeds while the mean $\log^2$ spans 27\%,
so the ordering has to be read off the continuous loss: the family is $5.4$ times
better even against the network's best seed."""),
]
applied, missed = 0, []
for old, new in FIX:
    if old in s:
        s = s.replace(old, new, 1)
        applied += 1
    else:
        missed.append(old.split("\n")[0][:64])
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print(f"applied {applied}/{len(FIX)} benchmark fixes")
for m in missed:
    print("  MISS:", m)
