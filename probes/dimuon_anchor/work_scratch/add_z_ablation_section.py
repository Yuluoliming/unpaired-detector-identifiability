"""Add the Z ablation result to the paper and correct the headline number's framing.

The paper argued the Z peak position must not be used (FSR bias) and then delivered
a checkpoint that used it. Retraining without it gives 28/36 instead of 22/36. This
adds a subsection that reports both and says plainly which checkpoint is which, and
marks the abstract's 22/36 as the delivered-with-Z number.

It does NOT switch the delivered checkpoint: that would require regenerating the seed
scatter, the tail sweep, the truth routes and the benchmark on the new model, which is
recorded as the next step rather than half-done.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

ANCHOR = r"\subsection{The two truth routes disagree per cell}"
assert ANCHOR in s, "anchor subsection not found"

block = r"""\subsection{The $Z$ position term was in the delivered model, and it hurt}
\label{sec:zablation}

The argument above says the $Z$ peak position is final-state-radiation biased and
must not be used as a scale reference. The delivered checkpoint did not follow that
argument: its fit report lists three $Z$ position bins at $p_T\in[40,200]$~GeV, and
they entered the loss. Retraining with otherwise identical settings and
\texttt{--regions jpsi} removes them, and the closure improves:

\begin{center}
\begin{tabular}{lcc}
\toprule
checkpoint & bins in the loss & closure \\
\midrule
delivered (\texttt{v10}) & 12 $J/\psi$ + 3 $Z$ position & $22/36$ \\
no-$Z$ ablation (\texttt{v17}) & 12 $J/\psi$ & $\mathbf{28/36}$ \\
\bottomrule
\end{tabular}
\end{center}

Sixteen cells flip, and they are spread across every $p_T$ bin rather than confined
to the high-$p_T$ cell where the $Z$ lives
(\texttt{z\_ablation.json}). That is expected from the architecture: the network
trunk is shared, so a constraint placed at high $p_T$ reshapes the response
everywhere. The experiment therefore confirms the paper's own argument --- the
$Z$ position carries the radiation bias into the calibration --- and it also means
the delivered checkpoint is not the best one available.

We report the delivered numbers as they stand ($22/36$) rather than silently
swapping the checkpoint, because every downstream number in this paper --- the seed
scatter, the tail-budget sweep, the truth routes and the benchmark table --- was
computed on the checkpoint that contains the $Z$ bins. Regenerating all of them on the
no-$Z$ model is the obvious next step and is not done here.

"""

s = s.replace(ANCHOR, block + ANCHOR, 1)
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("Z ablation subsection inserted before the truth-route subsection")
