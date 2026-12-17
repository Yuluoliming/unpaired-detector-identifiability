import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
anchor = r"""The truth kinematics are the observed pairs boosted to the PDG mass, which folds
in the trigger acceptance; feeding the generator prior instead widens the peak
visibly, because the resolution depends on $p_T$."""
new = r"""\subsection{The pseudo-truth construction, and the defect it contained}
\label{sec:boostfix}

The truth kinematics are the observed pairs rebuilt at the PDG mass, which folds
the trigger acceptance into the truth and makes the response the only unknown. The
rebuild must preserve the \emph{decay angles in the pair rest frame}: it is an
inverse Lorentz boost, a mass rescaling, and a forward boost. An earlier version
of this work instead used the lab pseudorapidity difference,
$\eta^*=(\eta_1-\eta_2)/2$ and $\phi^*=\phi_1-\phi_{\rm pair}$, which is only the
rest-frame direction when the pair has no transverse boost. The median dimuon
$p_T$ in this sample is $26$~GeV, so the condition fails for essentially every
event. A controlled test with the project's own physics routines shows the size:
a pair at $p_T=25$~GeV with two $12.595$~GeV muons, already at the exact
$J/\psi$ mass, comes back as $24.97$ and $0.19$~GeV, and rotating the event about
the beam axis changes the result by $50\%$
(\texttt{boost\_roundtrip.json}). The mass is right; the single-muon kinematics
are not, which is exactly what the conditional response is fitted on.

The construction now boosts each muon into the pair rest frame, rescales the
rest-frame momentum to the target mass, and boosts back
(\texttt{rest\_frame\_directions}, \texttt{rescale\_mass\_4vec}). It satisfies a
round trip to $10^{-13}$, is rotation covariant to machine precision, hits the
target mass to $10^{-10}$ and preserves the pair $(p_T,y)$
(\texttt{rebuild\_verification\_4vec.json}). All closure numbers in this work were
regenerated with the corrected construction; they are
\emph{lower} than those of earlier drafts, and the difference is the size of the
defect."""
assert anchor in s
s = s.replace(anchor, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("boostfix subsection inserted")
