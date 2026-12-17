"""Add the floor/identity/gauge metric to the paper.

Every closure number so far has been a pass count against an anchor whose own
fluctuation is +/-2%, which is why the count moves by 13 slices. Scoring in units of a
measured floor and a measured identity baseline cancels that: floor and model are both
measured against the same target.

Our numbers: floor 0.00291, identity 0.5506, model 0.0781, headroom 188, gauge 0.137.
That is 86% of the available headroom, and it is stable because the reference cancels.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

ANCHOR = r"\subsection{The pass count is not a stable statistic}"
assert ANCHOR in s, "anchor not found"

block = r"""\subsection{Scoring against a measured floor instead of a threshold}
\label{sec:gauge}

Every number above is a count of slices inside a fixed band, and the band is the same
size as the reference's own fluctuation, which is why the count moves by thirteen
slices. A metric that does not have this problem scores the model in units of a
\emph{measured} floor and a \emph{measured} identity baseline:

\begin{center}
\begin{tabular}{p{0.24\textwidth}p{0.62\textwidth}}
\toprule
quantity & definition \\
\midrule
floor & two disjoint draws of the same data compared to each other --- pure statistics \\
identity & no correction applied: the target against the truth kinematics \\
model & the simulator against the target \\
gauge & $(\text{model}-\text{floor})/(\text{identity}-\text{floor})$, clamped at zero \\
\bottomrule
\end{tabular}
\end{center}

A gauge of zero is the floor, one is no better than doing nothing. The point of the
construction is that the floor and the model are measured against the \emph{same}
target, so the reference's fluctuation is common to both and cancels. This is the
metric the OTUS study uses \citep{otus2021}, and it is the right one for a calibration.

On the $J/\psi$ dimuon mass distribution, on the delivered events,

\begin{center}
\begin{tabular}{lc}
\toprule
quantity & value \\
\midrule
floor & $0.00291$ \\
identity & $0.5506$ \\
model & $0.0781$ \\
headroom (identity/floor $-1$) & $188$ \\
gauge & $\mathbf{0.137}$ \\
\bottomrule
\end{tabular}
\end{center}

so the simulator closes $86\%$ of the available headroom
(\texttt{gauge\_vs\_identity.json}). Against the OTUS $J/\psi$ result of $0.125$ the
two are comparable. The headrooms are not: ours is $188$ and theirs is $7.3$, because
their identity is the model's own input, which already carries the detector smearing,
while ours is the data against kinematics rebuilt at the exact PDG mass --- a delta
function, and therefore a much worse no-op. The gauges compare the \emph{fraction of
available headroom closed}, not identical baselines, and that distinction is stated
because the raw numbers invite the wrong reading.

What this buys is a number that does not move when the analysis choices move. The pass
count could not be quoted; this can.

"""

s = s.replace(ANCHOR, block + ANCHOR, 1)
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("gauge subsection inserted")
