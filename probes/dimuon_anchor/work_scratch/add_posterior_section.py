"""Add the calibrated parameter posterior to the paper as the inverse problem.

The paper's x->z discussion is a per-event round trip, which is close to the identity
in this setup because the truth kinematics is rebuilt from the observed muons. The
inverse problem that actually exists is at the calibration level, and it can be solved
and calibrated:

    a0     0.2%     b  0.6%     sigma_eta  3.5%     sigma_phi  85%
    coverage 67.4% at the 68% level, 94.2% at the 95% level over 2000 toys

This adds it as a subsection and states that the per-event round trip is not the
inverse problem.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

ANCHOR = r"\subsection{No pair-level observable recovers the azimuthal resolution}"
assert ANCHOR in s, "anchor not found"

block = r"""\subsection{The inverse problem, and what it does not ask}
\label{sec:posterior}

The forward map is the simulator: truth kinematics in, reconstructed kinematics out.
The inverse is not a per-event encoder. In an autoencoder built for a latent theory
space the two directions are separate objects, but here the truth kinematics is
\emph{rebuilt from the observed muons} (\S\ref{sec:boostfix}), so a per-event
$x\to z$ map is close to the identity and measures nothing. The round-trip figure of
\S\ref{sec:extra} is a consistency check on the pipeline for exactly this reason.

The inverse problem this analysis actually has is at the calibration level: given the
20 measured conditional widths, what are the four response parameters? That is a
linear-Gaussian inverse problem, and it is solved by the Fisher matrix already
computed in \S\ref{sec:boundary}. Its posterior is

\begin{center}
\begin{tabular}{lcc}
\toprule
parameter & posterior width & relative \\
\midrule
$a_0$     & $1.4\times10^{-5}$ & $0.2\%$ \\
$b$       & $2.0\times10^{-6}$ & $0.6\%$ \\
$\sigma_\eta$ & $1.1\times10^{-5}$ & $3.5\%$ \\
$\sigma_\phi$ & $8.5\times10^{-5}$ & $\mathbf{85\%}$ \\
\bottomrule
\end{tabular}
\end{center}

with a strong degeneracy between $b$ and $\sigma_\phi$ (correlation $-0.77$). The
azimuthal width is not determined: its posterior is 85\% of its own central value,
which is the Bayesian restatement of the Fisher result in \S\ref{sec:boundary}.

A posterior is only useful if it is honest, so it was tested rather than asserted. In
2000 pseudo-experiments drawn from the same model, the 68\% credible region contains
the true parameters 67.4\% of the time and the 95\% region 94.2\%
(\texttt{parameter\_posterior.json}). The inference is therefore calibrated at the
stated level --- it is not overconfident --- while the $\sigma_\phi$ direction remains
genuinely unknown. Those two statements are compatible and both are needed.

What this does not establish is that the response \emph{model} is correct; the toy
tests the inference, not the physics. Section~\ref{sec:heldout} bounds what the
closure can say about the model, and the answer is that it cannot say much.

"""

s = s.replace(ANCHOR, block + ANCHOR, 1)
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("parameter-posterior subsection inserted")
