import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")

# 1) abstract: add the instrument-calibration clause after the scaling sentence
i = next(k for k,l in enumerate(lines) if "matters more than how many." in l)
add = r"""The test that produces these numbers is itself calibrated: applying one fixed
response to two truth ensembles moves the recovered width by a median $2.8\%$ and
by up to $64\%$ in the worst cell, so a closure of this form carries an intrinsic
bias and cannot separate a response error from an ensemble mismatch at the
few-percent level.""".split("\n")
lines[i+1:i+1] = add

# 2) closing paragraph at the end of the Discussion (before Methods)
j = next(k for k,l in enumerate(lines) if l.strip() == r"\section{Methods}")
closing = r"""\subsection{What this work establishes}

Three statements survive every check applied here, and they are ordered by how
little they depend on the model.

A set of narrow resonance peaks constrains a projection of the dimuon response,
not the response itself. On 20 conditional mass spectra the projection has no null
direction, and the direction it constrains worst is the azimuthal smearing, which
a back-to-back pair is blind to by symmetry.

That projection is cheap if the cells are chosen well and expensive if they are
not: the best four anchor cells come within a factor $1.6$ of the twenty-cell
answer, the median four are two orders worse, and the floor that remains is the
precision of the worst anchor rather than the number of cells.

The test itself has a measurable intrinsic bias. Applying one fixed response to
two truth ensembles moves the recovered width by a median of $2.8\%$, and that
alone accounts for about $40\%$ of the disagreement between the two truth routes
used here. A closure of this form is a $\sim$10\% instrument, and reporting it to
three significant figures would be reporting the instrument.

What would change the last statement is a truth ensemble that is genuinely
independent of the data being calibrated. This data set does not provide one: the
generator prior populates only five of the twenty $J/\psi$ cells after
reweighting, and the data-rebuilt truth is by construction the data itself. That
is the boundary of the method, and it is a boundary of the observable rather than
of the model.

""".split("\n")
lines[j:j] = closing
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("abstract clause + closing subsection added")
