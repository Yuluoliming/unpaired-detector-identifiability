from pathlib import Path

p = Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")

old_fisher = r"""\caption{Information spectrum of the four-parameter response from the 20
conditional mass spectra. Left: the $1\sigma$ uncertainty along each independent
eigen-direction, in units of the reference values $\theta_0$; the ratio of the
weakest to the strongest is $2.3\times10^{3}$, and there is no null direction
within the four-parameter family.
Right: the composition of the best and weakest combinations. The weakest is
$99.9\%$ azimuthal smearing: a common azimuthal rotation of the pair does not
change the mass, and a relative azimuthal smearing enters at first order in the
opening angle but contributes only $0.4\%$ of the added width variance.}"""

new_fisher = r"""\caption{Information spectrum of the four-parameter response from the 19 usable
conditional mass spectra (analytic Jacobian, measured per-cell errors, linearised
at $\theta_0$). Left: the $1\sigma$ uncertainty along each independent
eigen-direction, in units of the reference values $\theta_0$; the ratio of the
weakest to the strongest is $4.7\times10^{3}$, and there is no null direction
within the four-parameter family.
Right: the squared composition of the best and weakest combinations. The
best-constrained is $93.1\%$ $a_0$ and $6.8\%$ $b$; the weakest is
$99.1\%$ azimuthal smearing: a common azimuthal rotation of the pair does not
change the mass, and a relative azimuthal smearing enters at first order in the
opening angle but contributes only $0.4\%$ of the added width variance.}"""

old_scaling = r"""\caption{Information along the worst-constrained response direction against the
number of anchor cells used. The band spans random subsets; the solid line is
the median. The dotted line is the floor implied by the measured per-cell anchor
precision (median $0.35\%$). At four cells the choice of cells dominates: the
best four are within a factor $1.13$ of the twenty-cell result while the median
four are about fifty times worse.}"""

new_scaling = r"""\caption{Information along the worst-constrained response direction against the
number of anchor cells used, from the 19 usable conditional mass spectra
(analytic Jacobian, measured per-cell errors, linearised at $\theta_0$). The
solid line is the median over all subsets and the dashed line the best subset at
each cell count; the grey dashed line is the median for the npz Jacobian from
400 random subsets per count. The black dotted line is the floor implied by the
measured per-cell anchor precision (median $0.35\%$); the horizontal grey dotted
line marks $1.4\times$ the floor, and the vertical grey dotted line marks twelve
cells. At four cells the choice of cells dominates: the best four are within a
factor $1.13$ of the full-set floor while the median four are about fifty times
worse; the median subset reaches within a factor $1.4$ of the floor at twelve
cells.}"""

old_body = "The Fisher analysis uses all 20 anchor cells. Removing cells cannot improve the"
new_body = "The Fisher analysis uses all 20 anchor cells, 19 of them usable. Removing cells cannot improve the"

old_floor = "of the 20-cell floor of $4.09\\times10^{-4}$, while the median four-cell subset"
new_floor = "of the 19-cell floor of $4.09\\times10^{-4}$, while the median four-cell subset"

replacements = [
    ("fisher caption", old_fisher, new_fisher),
    ("scaling caption", old_scaling, new_scaling),
    ("body cell count", old_body, new_body),
    ("body floor count", old_floor, new_floor),
]

for name, old, new in replacements:
    n = s.count(old)
    assert n == 1, f"{name}: expected 1 match, found {n}"
    s = s.replace(old, new)

p.write_text(s, encoding="utf-8")
print("patched", len(replacements), "items")
for token, expected in [("\\section{", 7), ("\\end{document}", 1),
                        ("\\begin{figure}", 4), ("\\begin{table}", 3),
                        ("\\begin{equation}", 3)]:
    print(token, s.count(token), "expected", expected)
