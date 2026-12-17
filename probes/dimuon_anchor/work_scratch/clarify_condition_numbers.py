"""Distinguish the two condition numbers the paper reports.

`fisher_rank.py` computes sv_max/sv_min of the UNWEIGHTED Jacobian J. `anchor_scaling.py`
computes sqrt(lambda_max/lambda_min) of the Fisher matrix F = J^T C^-1 J, which equals
the condition number of the weighted Jacobian J C^-1/2, not of J. On this data they
are 113 and 96 (flat 1% covariance) -- close enough to look like the same number and
different enough to be two different quantities.

The paper describes both as "the Jacobian condition number". This edit names the
matrix in each place.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

FIX = [
    (r"""The result is quantitative. The Jacobian has condition number $113$: the conditional spectra""",
     r"""The result is quantitative. The unweighted Jacobian --- the map from the four
response parameters to the 20 conditional widths, before any anchor covariance is
applied --- has condition number $113$: the conditional spectra"""),

    (r"""errors the Jacobian condition number is $248$, against $96$ under a flat $1\%$""",
     r"""errors the \emph{weighted} Jacobian $J C^{-1/2}$ has condition number $248$,
against $96$ under a flat $1\%$; that is a different matrix from the unweighted one,
whose condition number is $113$"""),
]

applied = 0
for old, new in FIX:
    if old in s:
        s = s.replace(old, new, 1)
        applied += 1
    else:
        print("  MISS:", old.split("\n")[0][:70])

p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print(f"applied {applied}/{len(FIX)} condition-number clarifications")
