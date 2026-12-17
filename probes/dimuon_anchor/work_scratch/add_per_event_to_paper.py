"""Add the real per-event posterior to the paper, with its honest limitation.

An earlier draft said a per-event encoder is "close to the identity and measures
nothing". That was too quick: the truth has five free parameters after the mass
constraint, so the posterior does have a width. Computing it gives

    pT   0.69%      eta 7.9e-5      phi 0.117 mrad      ESS 7.5 of 16

and the width turns out to be the response's own width. The encoder propagates the
response uncertainty; it cannot reduce it. Coverage cannot be tested, because the
reference truth is rebuilt from the same muons.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

old = (r"""The inverse is not a per-event encoder. In an autoencoder built for a latent theory
space the two directions are separate objects, but here the truth kinematics is
\emph{rebuilt from the observed muons} (\S\ref{sec:boostfix}), so a per-event
$x\to z$ map is close to the identity and measures nothing. The round-trip figure of
\S\ref{sec:extra} is a consistency check on the pipeline for exactly this reason.""")

new = (r"""A per-event encoder does exist, and its width is the honest statement of how well
the truth is known given a measurement. It is obtained by importance sampling with the
response as the likelihood: draw residuals at the reference truth, invert them to
propose candidate truths, and reweight each by $p(x|z_m)/q(z_m)$. The resulting
per-event posterior has

\begin{center}
\begin{tabular}{lcc}
\toprule
quantity & posterior width & comment \\
\midrule
$p_T$ & $0.69\%$ & \\
$\eta$ & $7.9\times10^{-5}$ & \\
$\phi$ & $0.117$~mrad & \\
effective sample size & $7.5$ of $16$ & proposal adequate, not exact \\
\bottomrule
\end{tabular}
\end{center}

These widths are the response's own uncertainties. That is not a coincidence and it is
the main lesson of this subsection: because the truth kinematics is \emph{rebuilt from
the observed muons} (\S\ref{sec:boostfix}), the only uncertainty in going from $x$ to
$z$ is the response itself. An encoder here propagates that uncertainty; it cannot
reduce it. The round-trip figure of \S\ref{sec:extra} is a consistency check on the
pipeline for the same reason, and a coverage test on these events is impossible ---
a posterior centred on its own construction will pass any round-trip test.""")

assert old in s, "paragraph not found"
s = s.replace(old, new, 1)
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("per-event posterior added to the paper")
