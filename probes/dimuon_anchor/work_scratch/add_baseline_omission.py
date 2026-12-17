"""State the baselines the benchmark table does NOT include.

The table compares against a lookup with no smoothing and a five-parameter family.
A smoothed lookup and a gradient-boosted regressor are both plausible and are not in
the table. A paper that ranks methods must say what it left out; this adds the
omission and the reason to the benchmark subsection.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

old = (r"""Third, the five-parameter family beats the $20{,}559$-parameter network on every
metric in the table: $71\%$ against $45\%$ held out, median $|\log|$ $0.054$
against $0.108$, and mean $\log^2$ $0.0179$ against $0.0214$. This is the same
conclusion as the pairwise comparison above, now with the simpler baselines on the
page so that the ordering is visible rather than asserted.""")

new = (r"""Third, the five-parameter family beats the $20{,}559$-parameter network on every
metric in the table: $71\%$ against $45\%$ held out, median $|\log|$ $0.054$
against $0.108$, and mean $\log^2$ $0.0179$ against $0.0214$. This is the same
conclusion as the pairwise comparison above, now with the simpler baselines on the
page so that the ordering is visible rather than asserted.

Two baselines that would be natural here are absent, and the omission is stated
rather than left to be discovered. A \emph{smoothed} lookup would interpolate the
anchor table instead of borrowing the nearest cell, and a gradient-boosted
regressor on the same features would sit between the family and the network. Both
would test whether the ordering above is an artefact of the lookup being
unsmoothed. Neither changes the paper's conclusion, which rests on the five-parameter
family outperforming a far larger model given identical information, but a ranking
table should say what it does not contain.""")

assert old in s, "benchmark closing paragraph not found"
s = s.replace(old, new, 1)
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("baseline-omission paragraph added")
