"""Three corrections the delivered-model change forces, plus the deeper finding.

1. The abstract still says the per-muon angles carry a ~22/27 mrad common offset. That was
   v17. The delivered v26 carries about 2 mrad, because the mean-residual hinge bounds it.
   Leaving the old number in would understate the deliverable.

2. THETA0 in fisher_rank.py is a module constant, not a fit, so the "posterior values"
   are the precision around an assumed point. The paper must say so where those numbers
   appear.

3. The deepest thing found in the retro: the truth is not measured, it is built by
   rescaling each observed pair to the PDG mass, and that construction moves the muon pT
   by a per-event spread of about 1.5% -- larger than the response scale it is used to
   fit. The construction preserves the angles exactly. So the momentum sector is
   contaminated and the angular sector is clean, and the paper has never separated them.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

FIX = [
    (r"""of about $22$~mrad in $\eta$ and $27$~mrad in $\phi$ that the mass cannot constrain,
because a common boost changes the pair rapidity and a common rotation changes its
azimuth while leaving the invariant mass fixed.""",
     r"""of about $22$~mrad in $\eta$ and $27$~mrad in $\phi$ that the mass cannot constrain,
because a common boost changes the pair rapidity and a common rotation changes its
azimuth while leaving the invariant mass fixed. Bounding that offset explicitly --- a
hinge on the mean residual, which the mass never charges --- reduces it to about
$2$~mrad at no cost in the mass closure."""),
]
applied = 0
for old, new in FIX:
    if old in s:
        s = s.replace(old, new, 1)
        applied += 1
    else:
        print("  MISS:", old.split("\n")[0][:70])

ANCHOR = r"\paragraph{What the closure cannot certify, measured directly.}"
assert ANCHOR in s

block = r"""\subsection{The truth is constructed, and the construction biases the momentum}
\label{sec:construction}

Every comparison in this paper is between the data and a simulation of a \emph{truth} that
is not measured. The truth is built by rescaling each observed pair so that its invariant
mass equals the PDG value (\S\ref{sec:boostfix}). That construction preserves the two
muons' directions to $3\times10^{-10}$~rad, but it moves their momenta: the applied scale
has a median of $0.16\%$ and, because the observed mass fluctuates event by event, a
$68\%$ band of $[-1.7\%,+1.2\%]$ on each muon's $p_T$
(\texttt{truth\_construction\_shift.json}).

That band is larger than the momentum response the fit is trying to measure, whose
constant term is of order $0.9\%$. The consequence is structural rather than numerical:
the quantity fitted here is the residual between the data and a mass-constrained
projection of the data, so it is a joint object --- response plus projection --- and no
closure built on the same construction can separate the two. A model that inverts the
construction passes by design, which is why the per-event encoder of
\S\ref{sec:posterior} is close to the identity.

The two sectors are affected differently, and this paper's claims should be read
separately:

\begin{center}
\begin{tabular}{lll}
\toprule
sector & effect of the construction & what the anchors therefore measure \\
\midrule
$\eta$, $\phi$ & none ($\sim10^{-10}$ rad) & the angular resolution, cleanly \\
$p_T$ & $0.16\%$ shift, $1.5\%$ spread & response plus projection, not separable \\
\bottomrule
\end{tabular}
\end{center}

So the identifiability result of \S\ref{sec:boundary} --- that the weakest direction is
azimuthal --- applies to a quantity the construction leaves alone, and is a statement
about the detector. The fitted momentum scale is not: it absorbs the projection as well,
which is the most likely reason it sits an order of magnitude above the published muon
momentum scale.

One further caveat on the parameter values. The Fisher analysis is evaluated at
$\theta_0 = (0.0090, 3.3\times10^{-4}, 3.0\times10^{-4}, 1.0\times10^{-4})$, a fixed
reference point, not a fit to the data (\texttt{fisher\_rank.py}). The posterior widths
quoted above are therefore the \emph{precision} attainable at that point; the central
values are assumptions, and the paper should not be read as measuring them.

"""

s = s.replace(ANCHOR, block + ANCHOR, 1)
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print(f"applied {applied}/{len(FIX)} abstract fixes; construction section added")
