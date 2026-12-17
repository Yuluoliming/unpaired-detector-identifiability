"""Update the abstract's uncertainty budget for the no-Z delivered model.

    truth route     +/-2 -> +/-6   (28 vs 22)
    training seed   +/-1 -> +/-4   (28, 20, 20)
    tail budget     13..27 -> 13..28

The seed and truth-route terms grew because the earlier values came from comparing
checkpoints that differed in the Z bins as well as in the variable being varied.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

old = (r"""the headline count carries $\pm8$ slices from reference
fluctuations, $\pm2$ from the truth route and $\pm1$ from the training seed --- and a
further $\pm7$ from the tail budget, which is the only hyperparameter chosen after
seeing results. Because that last term dominates, we do not headline a slice count:
the same model closes between 13 and 27 of 36 slices depending on the tail budget
alone.""")
new = (r"""the headline count carries $\pm8$ slices from reference
fluctuations, $\pm6$ from the truth route and $\pm4$ from the training seed --- and a
further $\pm7$ from the tail budget, which is the only hyperparameter chosen after
seeing results. Because those terms are comparable, we do not headline a slice count:
the same model closes between 13 and 28 of 36 slices depending on the tail budget
alone.""")

assert old in s, "abstract uncertainty sentence not found"
s = s.replace(old, new, 1)
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("abstract uncertainty budget updated")
