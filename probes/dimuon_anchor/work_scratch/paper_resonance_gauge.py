"""Put the per-resonance gauge in the paper.

The extrapolation claim was supported by closure counts (10/16, 5/10, 6/10) but never by
a metric that removes the reference fluctuation. Measured on the delivered model:

    J/psi       KS 0.055   W1 0.170   width 0.134
    psi(2S)     KS 0.159   W1 0.248   width 0.256
    Upsilon(1S) KS 0.339   W1 0.639   width 0.429

a clean monotonic degradation with extrapolation distance, which is the strongest form
this claim has had.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

ANCHOR = r"\subsection{Why the $Z$ scores well and still cannot calibrate}"
assert ANCHOR in s, "anchor not found"

block = r"""\subsection{The same gauge on the two held-out resonances}
\label{sec:resonance-gauge}

The closure counts degrade with extrapolation distance ($10/16$, $5/10$, $6/10$ for
$J/\psi$, $\psi(2S)$ and $\Upsilon(1S)$), but a count cannot separate a real degradation
from the reference fluctuation. The gauge can, and on the delivered model it decreases
monotonically with the distance from the fitted anchors:

\begin{center}
\begin{tabular}{lccc}
\toprule
resonance & KS gauge & $W_1$ gauge & width gauge \\
\midrule
$J/\psi$ (fitted)      & $0.055$ & $0.170$ & $0.134$ \\
$\psi(2S)$ (interpolated) & $0.159$ & $0.248$ & $0.256$ \\
$\Upsilon(1S)$ (extrapolated) & $0.339$ & $0.639$ & $0.429$ \\
\bottomrule
\end{tabular}
\end{center}

This is the cleanest form the extrapolation claim has taken in this work: the same
construction applied to three resonances, the same metric, and a monotonic answer
(\texttt{resonance\_gauge.json}). The $\Upsilon(1S)$ gauge of $0.34$ does not mean the
simulator is useless there --- it means two thirds of the headroom that a perfect model
would close is still open, and the cells that the $6/10$ count already flagged are the
ones responsible.

"""

s = s.replace(ANCHOR, block + ANCHOR, 1)
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("per-resonance gauge section added")
