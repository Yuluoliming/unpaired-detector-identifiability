import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
i = next(k for k,l in enumerate(lines) if l.startswith(r"\subsection{The closure instrument, calibrated}"))
block = r"""\subsection{What extra observable would recover the missing direction}
\label{sec:extra}

The mass is nearly blind to the azimuthal smearing by symmetry. The constructive
question is what else could be measured, and two versions of the same idea bracket
the answer (\texttt{observable\_gain.json}). Both use the laboratory opening angle
between the two muons, which the open data already contain; they differ in what is
compared.

With the \emph{raw} per-cell width of the opening angle, adding it improves the
worst-constrained direction by a factor $1.0$: nothing. The reason is measurable.
The spread of the opening angle across the events of one cell is $29.7$~mrad, while
a $\sigma_\phi$ of $10^{-4}$ moves it by about $0.006$~mrad. The kinematic spread of
the cell swamps the smearing by three orders of magnitude.

With the \emph{residual} of the opening angle against the unsmeared truth of the
same event, the residual width is $0.1$~mrad and adding it improves the worst
direction by a factor of $\mathbf{5.5}$. The mass alone gives
$1.6\times10^{-4}$; the two together give $2.9\times10^{-5}$.

The $5.5$ is an upper bound, and saying so is the point. The residual needs a
per-event truth estimate, which the data do not provide. What a real analysis would
do is model the decay-angle distribution of a two-body resonance in each
$(m,p_T,y)$ cell --- analytic up to the acceptance --- and fit the smearing to the
\emph{shape} of the opening-angle distribution rather than to its width. The
information content of that practical observable lies between the two numbers
above, and locating it is the single most valuable next measurement this work
identifies.

What it does not need is new data. The muon directions are already in the release;
what is missing is a forward model of the opening-angle distribution, not a new
sample.

"""
lines[i:i] = block.split("\n")
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("extra-observable subsection inserted")
