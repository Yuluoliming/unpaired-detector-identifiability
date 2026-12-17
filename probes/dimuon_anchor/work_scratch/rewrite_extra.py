import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
i0 = next(k for k,l in enumerate(lines) if l.startswith(r"\subsection{What extra observable would recover the missing direction}"))
i1 = next(k for k,l in enumerate(lines) if k > i0 and l.strip().startswith(r"\subsection{The closure instrument, calibrated}"))
new = r"""\subsection{No reconstructed-pair observable recovers the azimuthal direction}
\label{sec:extra}

The mass is nearly blind to the azimuthal smearing by symmetry. The constructive
question is what else could be measured, and the answer here is a negative result
obtained three ways (\texttt{observable\_gain.json}, \texttt{angle\_residual.json}).
All three use the laboratory opening angle between the two muons, which the open
data already contain; they differ in what is subtracted.

Using the \emph{raw} per-cell width of the opening angle, adding it improves the
worst-constrained direction by a factor $1.0$. Using the residual against an
\emph{analytic} expectation --- the median opening angle for the event's measured
$(m,p_T,y)$, which is computable without truth --- improves it by $1.1$. Using the
residual against a \emph{per-event truth} improves it by $5.5$, and that number is
the one that cannot be used.

Why the difference is decisive rather than incremental. At fixed $(m,p_T,y)$ the
opening angle varies by about $55$~mrad with the decay orientation, while a
$\sigma_\phi$ of $10^{-4}$ moves its width by $0.009$~mrad. The relative
sensitivity is $1.6\times10^{-4}$ against a per-cell measurement precision of
$10^{-2}$, so the smearing sits a factor $62$ below what the width can resolve. A
per-event truth removes the decay-orientation spread entirely, which is why it gives
$5.5$: it is not an attainable amount of information.

The conclusion is therefore not "the opening angle is the next observable" but
something narrower and more useful. \emph{No observable formed from the
reconstructed pair} recovers the azimuthal resolution at the precision the other
parameters are measured to, because the decay orientation is an unconstrained
per-event nuisance that enters the pair-level kinematics at three orders of
magnitude above the effect. What would help is information from below the pair:
track segments or hits, where the angular deflection is measured before the pair is
formed. That is a different experiment with different data, and this data set does
not contain it.

"""
lines[i0:i1] = new.split("\n")
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("extra-observable subsection rewritten as the measured negative result")
