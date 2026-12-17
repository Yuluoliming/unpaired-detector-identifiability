
p="C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex"
s=open(p,encoding="utf-8").read()
old = """A gauge of zero is the floor, one is no better than doing nothing. The point of the
construction is that the floor and the model are measured against the \\emph{same}
target, so the reference's fluctuation is common to both and cancels. This is the
metric the OTUS study uses \\citep{otus2021}, and it is the right one for a calibration.

On the $J/\\psi$ dimuon mass distribution, the three gauges depend strongly on how wide
a window is compared --- because that is exactly the choice that decides whether the
tails are in the sample:

\\begin{center}
\\begin{tabular}{cccccc}
\\toprule
window & core width, data & core width, sim & KS gauge & $W_1$ gauge & width gauge \\\\
\\midrule
$\\pm0.03$ & $18.4$ & $18.9$ & $0.050$ & $0.060$ & $0.020$ \\\\
$\\pm0.05$ & $26.7$ & $27.6$ & $\\mathbf{0.061}$ & $\\mathbf{0.067}$ & $\\mathbf{0.031}$ \\\\
$\\pm0.08$ & $34.6$ & $33.5$ & $0.050$ & $0.080$ & $0.028$ \\\\
$\\pm0.15$ & $45.5$ & $34.7$ & $0.140$ & $0.294$ & $0.234$ \\\\
\\bottomrule
\\end{tabular}
\\end{center}

In a $\\pm50$~MeV window around the peak --- where the combinatoric background is small
enough that no subtraction is needed and both samples are pure signal --- the core
widths agree to $0.9$~MeV out of $26.7$, and all three gauges sit below $0.07$: the
simulator closes between $93\\%$ and $94\\%$ of the available headroom in the core. The degradation at wider windows is the tail, and it is not attributable to the
model: the measured tail mixes the resonance's own radiation with combinatoric
background, and this analysis has no background model that could separate them
(\\S\\ref{sec:tail}).

Two earlier versions of this table are withdrawn, and the reason is instructive. On raw
data the background inflated the data's width to $45.6$~MeV against the simulator's
$34.5$ and the $W_1$ gauge reached $2.05$; subtracting sidebands then removed the
signal's own tail as well, dropping the data to $26.7$~MeV and pushing $W_1$ to $3.57$.
Both numbers were artefacts of the estimator, not properties of the model
(\\texttt{gauge\\_verdict.json}). The lesson is the same one \\S\\ref{sec:instrument}
makes: a calibration is only as good as the instrument used to read it.

 On the Wasserstein
distance its gauge is $2.05$: \\emph{worse than doing nothing}. The two are compatible
because $W_1$ is linear in the distance travelled, so the $6\\%$ tail component --- which
sits hundreds of MeV away from the core --- dominates it, while KS counts only the
fraction of events displaced and is nearly blind to a small distant tail. A KS-only
report would have flattered the simulator by exactly the defect that
\\S\\ref{sec:tail} quantifies.

The width metric is the one a calibration actually wants, and its gauge is $0.238$:
three quarters of the headroom closed, with the remaining quarter being the tail. The headrooms are not: ours is $188$ and theirs is $7.3$, because
their identity is the model's own input, which already carries the detector smearing,
while ours is the data against kinematics rebuilt at the exact PDG mass --- a delta
function, and therefore a much worse no-op. The gauges compare the \\emph{fraction of
available headroom closed}, not identical baselines, and that distinction is stated
because the raw numbers invite the wrong reading.

What this buys is a number that does not move when the analysis choices move. The pass
count could not be quoted; this can."""
new = """A gauge of zero is the floor, one is no better than doing nothing. The point of the
construction is that the floor and the model are measured against the \\emph{same}
target, so the reference's fluctuation is common to both and cancels. This follows the
floor/identity reference used in the OTUS study \\citep{otus2021}; we re-implement it on
these events rather than importing their numbers, because their identity baseline is the
model's own smeared input while ours is the data against kinematics rebuilt at the exact
PDG mass. The two are not the same no-op, so only a closed fraction could be compared.

On the $J/\\psi$ dimuon mass distribution, the three gauges depend strongly on how wide
a window is compared --- because that is exactly the choice that decides whether the
tails are in the sample:

\\begin{center}
\\begin{tabular}{cccccc}
\\toprule
window & core width, data & core width, sim & KS gauge & $W_1$ gauge & width gauge \\\\
\\midrule
$\\pm0.03$ & $18.5$ & $18.3$ & $0.037$ & $0.055$ & $0.008$ \\\\
$\\pm0.05$ & $26.7$ & $26.1$ & $\\mathbf{0.042}$ & $\\mathbf{0.060}$ & $\\mathbf{0.018}$ \\\\
$\\pm0.08$ & $34.4$ & $31.3$ & $0.053$ & $0.097$ & $0.084$ \\\\
$\\pm0.15$ & $45.1$ & $32.8$ & $0.134$ & $0.302$ & $0.271$ \\\\
\\bottomrule
\\end{tabular}
\\end{center}

In a $\\pm50$~MeV window around the peak --- where the combinatoric background is small
enough that no subtraction is needed and both samples are pure signal --- the core
widths agree to $0.6$~MeV out of $26.7$, and the three gauges are $0.042$, $0.060$ and
$0.018$: the simulator closes $96\\%$, $94\\%$ and $98\\%$ of the available headroom on
the KS distance, the Wasserstein distance and the core width respectively. The
degradation at wider windows is the tail, and it is not attributable to the model: the
measured tail mixes the resonance's own radiation with combinatoric background, and
this analysis has no background model that could separate them (\\S\\ref{sec:tail}). At
$\\pm150$~MeV the gauges are $0.134$, $0.302$ and $0.271$, and none of the three is a
statement about the response.

Two attempts to score the full distribution are withdrawn, and the reason is
instructive. On raw data the background inflates the data's interquartile width to
$45.6$~MeV against the simulator's $34.5$, and the $W_1$ gauge reaches $2.05$;
subtracting sidebands then removes the signal's own tail as well, dropping the data to
$26.7$~MeV and pushing $W_1$ to $3.57$. Both numbers are artefacts of the estimator
(\\texttt{gauge\\_verdict.json}, \\texttt{gauge\\_background\\_subtracted.json}). A
full-distribution gauge is therefore not quoted: with this data set the background and
the signal tail are degenerate, and neither treatment measures the model. The lesson is
the same one \\S\\ref{sec:instrument} makes: a calibration is only as good as the
instrument used to read it.

The width metric is the one a calibration actually wants. In the $\\pm50$~MeV window its
gauge is $0.018$ --- $98\\%$ of the headroom closed, the remaining $2\\%$ being the
tail; at $\\pm150$~MeV it is $0.271$. What this buys is a number defined against a
measured floor, so it does not inherit the reference fluctuation. What it does not buy
is a full-distribution statement, which this data set cannot support."""
assert s.count(old)==1, ("COUNT", s.count(old))
s=s.replace(old,new)
open(p,"w",encoding="utf-8").write(s)
print("gauge replaced")
