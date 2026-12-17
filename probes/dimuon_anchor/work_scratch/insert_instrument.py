import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
i = next(k for k,l in enumerate(lines) if l.startswith(r"\subsection{How many anchor cells are needed}"))
block = r"""\subsection{The closure instrument, calibrated}
\label{sec:instrument}

The two truth routes disagree. To find out how much of that is the instrument
rather than the model, hold the model fixed and change only the ensemble: apply one
fitted response to the data-rebuilt truth and to the reweighted generator prior, in
the same cells, and compare the resulting widths.

The ensemble alone moves the width by a median ratio of $1.028$, with a range of
$0.974$--$1.638$ across the cells where the prior has coverage
(\texttt{ensemble\_bias.json}). Two of those five cells exceed the $10\%$ band with
the model held completely fixed. Put against the observed route-to-route
disagreement, the ensemble explains about $42\%$ of it.

Two things follow, and the first is a restriction this paper has to accept. A
closure of the form used here carries an intrinsic bias of order $3\%$ in the
median cell and up to $60\%$ in the worst, which no model can remove, because it
is the difference between two ensembles fed to the same response. Claims at the
few-percent level are therefore inside the instrument.

The second is a measurement in its own right, and it is the quantitative form of
the kinematic mismatch noted earlier: of the 20 $J/\psi$ cells only \emph{five}
have enough prior events after reweighting to be compared at all. The generator
prior is not a substitute for the data's own kinematics, and no amount of
reweighting changes which cells it can populate.

What the closure can therefore support is a statement at the $\sim$10\% level on
the cells where both ensembles live, and an aggregate count with the ambiguities
already quoted. It cannot separate a response error from an ensemble mismatch of
this size, and this paper does not claim that it does.

"""
lines[i:i] = block.split("\n")
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("instrument-calibration subsection inserted")
