"""Add the other two gauges: W1 exposes a tail problem that KS hides.

    mass_ks           gauge 0.137   (86% of headroom closed)
    mass_w1           gauge 2.047   (worse than doing nothing)
    mass_width_error  gauge 0.238   (76% closed)

W1 is linear in distance, so the 6% tail component drags it far from the data, while
KS is insensitive to a small number of distant events. Reporting only KS would have
flattered the simulator. This replaces the single-metric claim with the three-metric
table and says plainly that the tail is the reason.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

old = (r"""On the $J/\psi$ dimuon mass distribution, on the delivered events,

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
two are comparable.""")

new = (r"""On the $J/\psi$ dimuon mass distribution, on the delivered events, three
metrics are scored because one is not enough:

\begin{center}
\begin{tabular}{lccccc}
\toprule
metric & floor & identity & model & gauge & headroom \\
\midrule
mass KS & $0.00291$ & $0.5506$ & $0.0781$ & $\mathbf{0.137}$ & $188$ \\
mass $W_1$ [GeV] & $0.00021$ & $0.0398$ & $0.0813$ & $\mathbf{2.05}$ & $184$ \\
width rel.\ error & $0.0057$ & $1.00$ & $0.242$ & $0.238$ & $174$ \\
\bottomrule
\end{tabular}
\end{center}

The three do not tell the same story, and that is the point of reporting all of them.
On the Kolmogorov--Smirnov distance the simulator closes $86\%$ of the headroom, and
against the OTUS $J/\psi$ result of $0.125$ it is comparable. On the Wasserstein
distance its gauge is $2.05$: \emph{worse than doing nothing}. The two are compatible
because $W_1$ is linear in the distance travelled, so the $6\%$ tail component --- which
sits hundreds of MeV away from the core --- dominates it, while KS counts only the
fraction of events displaced and is nearly blind to a small distant tail. A KS-only
report would have flattered the simulator by exactly the defect that
\S\ref{sec:tail} quantifies.

The width metric is the one a calibration actually wants, and its gauge is $0.238$:
three quarters of the headroom closed, with the remaining quarter being the tail.""")

assert old in s, "gauge table block not found"
s = s.replace(old, new, 1)
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("three-metric gauge added")
