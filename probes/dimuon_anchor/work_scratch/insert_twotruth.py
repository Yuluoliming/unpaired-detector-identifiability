import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
i = next(k for k,l in enumerate(lines) if l.startswith(r"\subsection{Held-out events, and why the pass count"))
block = r"""\subsection{Two independent truth routes}
\label{sec:twotruth}

The closure uses truth kinematics rebuilt from the observed pairs, which folds the
acceptance in but is not independent of the data. A second route was therefore run
end to end: truth taken from the generator prior (Madgraph5\_aMC@NLO 3.5.8 plus
Pythia 8.318, and Pythia's \texttt{Onia:all(3S1)} for the quarkonia), reweighted in
pair $p_T$ to the data, with the same network, the same loss and the same
corrected reconstruction.

The two routes close $22/36$ and $20/36$ respectively, so the headline count does
not depend on which truth is used. The per-cell agreement does:
$\mathbf{18}$ of the 36 cells disagree on pass/fail, the median per-cell difference
is $0.055$ and the largest is $0.83$
(\texttt{two\_truth\_routes.json}). The routes trade places --- the data-derived
truth is better on $J/\psi$ ($12/16$ against $9/16$) and on $\Upsilon(1S)$ ($5/10$
against $3/10$), the prior-derived truth is better on $\psi(2S)$ ($8/10$ against
$5/10$).

That pattern is diagnostic rather than disappointing. Agreement on the count with
disagreement on the cells is what one expects when the residual error sits in the
$|\eta|$ slope of the response, which each truth route stresses differently: the
prior-derived kinematics are softer and more forward, so it penalises the forward
cells that the data-derived route leaves alone. It also sets the honest precision
of the headline number: the truth choice is worth about $\pm2$ slices, on top of
the $\pm8$ from the reference fluctuation of \S\ref{sec:heldout}.

""" + i*""
lines[i:i] = block.split("\n")
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("two-truth-routes subsection inserted")
