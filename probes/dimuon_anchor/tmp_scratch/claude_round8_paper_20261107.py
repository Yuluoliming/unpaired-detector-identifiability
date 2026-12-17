"""Paper rewrite after rounds 6-8 (Claude, 2026-11-07).

Folds in: G2 error-model sensitivity (round 6), FSR in the truth (rounds 7-8),
and the withdrawal of the generator-prior second-ensemble results (round 8:
after the data's single-muon acceptance the J/psi prior has N_eff < 100 in
every cell). Source numbers: docs/round8_summary_for_paper.md.
"""
import re
import sys
from pathlib import Path

P = Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
s = P.read_text(encoding='utf-8')
log = []


def wpat(x):
    return re.escape(re.sub(r'\s+', ' ', x.strip())).replace(r'\ ', r'\s+')


def rep(old, new, tag):
    global s
    m = list(re.finditer(wpat(old), s))
    if len(m) != 1:
        sys.exit('FAIL %s: %d matches' % (tag, len(m)))
    s = s[:m[0].start()] + new + s[m[0].end():]
    log.append(tag)


def rep_block(start, end, new, tag):
    global s
    a = list(re.finditer(wpat(start), s))
    z = list(re.finditer(wpat(end), s))
    if len(a) != 1 or len(z) != 1 or a[0].start() > z[0].start():
        sys.exit('FAIL %s: start %d end %d' % (tag, len(a), len(z)))
    s = s[:a[0].start()] + new + s[z[0].end():]
    log.append(tag)


def counts(t):
    return [t.count(k) for k in (r'\section{', r'\end{document}', r'\begin{figure', r'\begin{table', r'\begin{equation')]


before = counts(s)

# ---------------- abstract ----------------
rep_block(r"""Linearised at a reference response, and with the two muons smeared""",
          r"""the 19-cell floor, and the median four are fifty times worse.""",
          r"""Linearised at a reference response, and with the two muons smeared
independently, the 19 usable anchor cells constrain the constant term of the
momentum resolution, $a_0$, to $0.12$--$0.75\%$ and its $p_T$ slope $b$ to
$1.5$--$3.2\%$ of their values, the ranges spanning two expansion points, two
per-cell error models and whether final-state radiation (FSR) is part of the
truth; $b$ is constrained mainly through the three usable cells above 40~GeV,
which the trained model does not use. The value of $a_0$ itself is not
identified: the widths fix only a combination of $a_0$, an event-level scale
common to both muons and the quarkonium FSR, which the delivered response
absorbs. Putting FSR into the truth lowers the fitted $a_0$ from $0.90\%$ to
$0.55\%$, and without an assumed $|\eta|$ dependence $a_0$ is bounded only to
$0$--$0.91\%$. The azimuthal resolution is not measured: its marginal
uncertainty is several times its reference value at either expansion point.
Which cells are measured matters more than how many: the best four, selected
with knowledge of the Jacobian, come within a factor $1.13$--$1.23$ of the
19-cell floor, and the median four are $32$--$51$ times worse.""", 'abstract')

# ---------------- introduction ----------------
rep(r"""(Secs.~\ref{sec:instrument} and~\ref{sec:twotruth})""",
    r"""(Secs.~\ref{sec:instrument} and~\ref{sec:fsr})""", 'intro ref')

# ---------------- Fisher section: error model and FSR ----------------
rep(r"""and the $0.17\%$ above is the precision of the combination.""",
    r"""and the $0.17\%$ above is the precision of the combination.

Two further inputs move these numbers. The per-cell errors are single-fit
covariances; an event-level bootstrap of six cells finds them low by a median
factor $1.42$, and the background-order variation of Sec.~\ref{sec:setup} is
not in them. With both included, the marginals at $\theta_0$ become $0.60\%$,
$3.2\%$, $142\%$ and about $1300\%$. Final-state radiation enters through the
truth (Sec.~\ref{sec:fsr}): the data-rebuilt truth sits at the PDG mass, so the
quarkonium FSR in the data is absorbed by the fitted response. With FSR drawn
into the truth, the family refit moves from $a_0=0.90\%$, $s=0.43$ to
$a_0=0.55\%$, $s=0.80$; at that point the $a_0$ marginal is $0.23\%$ with the
measured errors and $0.75\%$ with the inflated ones, and $b$ is constrained to
$1.5\%$ and $2.9\%$. The constant term of the delivered response is therefore a
detector-plus-radiation quantity, and with FSR in the truth the
fixed-total-width interval for $a_0$ becomes $0$--$0.55\%$.

""", 'fisher G2+FSR')

# ---------------- cell scaling: stability of the best four ----------------
rep(r"""many. The best four are the cells with""",
    r"""many. With the measured errors the best four are the cells with""", 'best four lead')
rep(r"""and $1.8<\overline{|\eta|}<2.4$, $15<\overline{p_T}<40$~GeV.""",
    r"""and $1.8<\overline{|\eta|}<2.4$, $15<\overline{p_T}<40$~GeV. That
identity is not stable: with the inflated per-cell errors of
Sec.~\ref{sec:fisher}, or at the FSR-consistent expansion point, the optimum can
change by one cell while its ratio to the floor stays within $1.18$--$1.23$,
and the median four are $32$--$42$ times worse.""", 'best four stability')

# ---------------- closure: second ensemble sentence ----------------
rep(r"""The second truth ensemble adds another three
slices (Sec.~\ref{sec:twotruth}).""",
    r"""Treating final-state radiation as part of the truth moves the
histogram count to 7--9/36 (Sec.~\ref{sec:fsr}).""", 'closure second ensemble')

# ---------------- precision of the closure: prior withdrawn ----------------
rep(r"""model error or an instrument bias. Two measurements separate them.""",
    r"""model error or an instrument bias. Two measurements would separate them; only
the second is available here.""", 'instrument two measurements')
rep_block(r"""The first changes only the truth ensemble while holding the model fixed.""",
          r"""prior is not a substitute for the data's own kinematics.""",
          r"""The first would change only the truth ensemble while holding the model
fixed, comparing the data-rebuilt truth with an independent generator truth in
the same cells. The generator prior cannot provide it. Of $300{,}000$ generated
$J/\psi$ pairs, $576$ pass the single-muon acceptance of the data
($p_T>3.5$~GeV, $|\eta|<2.4$); after reweighting in pair $p_T$ their effective
sample size is at most $91$ in any $J/\psi$ cell and $3$--$7$ at
$8<\overline{p_T}<15$~GeV, and only three $\psi(2S)$ and eight $\Upsilon(1S)$
cells reach an effective sample size of 100. Retraining on that prior closes 16,
21 and 12 of 36 slices in three seeds. Comparisons with this prior are therefore
not quoted; an independent truth ensemble needs paired simulation, which this
analysis does not use.""", 'instrument prior withdrawn')

# ---------------- two truth ensembles -> FSR subsection ----------------
rep_block(r"""\subsection{Comparison of two truth ensembles}""",
          r"""24/36, and neither is independent.""",
          r"""\subsection{Final-state radiation in the truth}
\label{sec:fsr}

The data-rebuilt truth sits exactly at the PDG mass and therefore carries no
final-state radiation, while the quarkonium peaks in data do. The response is
fitted to widths and peak positions that include the radiation, so it absorbs
it; the $Z$ is treated differently, because its generator truth retains FSR
(Sec.~\ref{sec:z}). To measure what this choice does, FSR was drawn into the
truth from a single-muon kernel: the ratio $x$ of each muon's rest-frame
momentum after and before QED radiation, from \textsc{Pythia}~8.318 with QED
radiation in hadronic decays switched on, for a single resonance generated at
fixed transverse momentum and decayed to $\mu^+\mu^-$ (Sec.~\ref{sec:methods}).
In that sample $x$ does not depend on the resonance momentum: its fifth
percentile is $0.981$--$0.982$ for the $J/\psi$ at 2, 10 and 30~GeV. In a full
production sample it does, through the rest of the event, and a production
kernel binned in pair $p_T$ is used as a variant.

With FSR in the truth, the simulated peak moves down by $2.5$~MeV at the
$J/\psi$ and $6.9$~MeV at the $\Upsilon(1S)$, $62\%$ and $51\%$ of the anchor
peak offsets from the PDG mass. Retraining the network on that truth (three
seeds) leaves the training-consistent closure at 29--33/36 but moves the
histogram closure from 21/36 to 7--9/36: the Gaussian-plus-quadratic fit absorbs
the radiative tail differently in a signal-only simulation and in data with
background, so the histogram count depends on how FSR is treated. On the
held-out resonances the soft-estimator comparison is unchanged --- family
16/20, network 14--17/20, paired pass difference $+0.05$ with McNemar $p=1.0$
--- while the histogram rows fall to 2--5/20 for the same reason. The refitted
family is discussed in Sec.~\ref{sec:fisher}. The delivered model keeps the
FSR-free truth so that every headline number uses one construction; the
radiation is part of what its momentum terms describe.""", 'FSR subsection')

# ---------------- Z section: prior-based position runs withdrawn ----------------
rep(r"""Adding the $Z$ peak position to the loss illustrates the same boundary. With the
$Z$ truth rebuilt at the PDG mass, which erases the FSR shift, the three
position-only bins close 6/36 against 21/36 for the no-$Z$ model. With the $Z$
truth taken from the generator prior, which retains FSR, the same three bins
close 22--24/36 in three seeds against 18--21/36 without them, and the position
means agree with data to a few MeV. The gains are three, five and one slices, inside the
seed spread, and do not make the $Z$ a width anchor: in a same-estimator""",
    r"""Adding the $Z$ peak position to the loss as a position-only term was tried as
a cross-check. With the $Z$ truth rebuilt at the PDG mass, which erases the FSR
shift, the three position-only bins close 6/36 against 21/36 for the no-$Z$
model; the runs with a generator $Z$ truth predate the acceptance correction of
Sec.~\ref{sec:instrument} and are not quoted. The $Z$ is not a width anchor
either: in a same-estimator""", 'Z position runs')

# ---------------- discussion ----------------
rep(r"""$a_0$ too is only bounded unless
its $|\eta|$ dependence is modelled.""",
    r"""$a_0$ too is only bounded unless
its $|\eta|$ dependence is modelled. The quarkonium final-state radiation,
absorbed by the response, moves the fitted $a_0$ by $39\%$ (Sec.~\ref{sec:fsr}).""", 'discussion FSR')
rep(r"""come within a factor
1.13 of the 19-cell floor, the median four are about fifty times worse, and the""",
    r"""come within a factor
1.13--1.23 of the 19-cell floor, the median four are 32--51 times worse, and the""", 'discussion best four')
rep(r"""test itself is measurably sensitive to its truth ensemble: applying one fixed response to two
truth ensembles moves the recovered width by a median of $2.7\%$, which alone
accounts for about $42\%$ of the disagreement between the two truth ensembles.""",
    r"""test itself is a few-percent instrument: training seeds alone scatter the
per-cell width by $4.3\%$, and the histogram count moves from 21/36 to 7--9/36
when the radiation is moved into the truth.""", 'discussion instrument')
rep(r"""Within this ntuple the generator prior populates
only five of the twenty grid cells after reweighting, and the data-rebuilt""",
    r"""Within this ntuple the generator prior, after the data's
acceptance, has an effective sample size below 100 in every $J/\psi$ cell, and
the data-rebuilt""", 'discussion prior')

# ---------------- methods ----------------
rep(r"""a Crystal-Ball fit per cell was not performed.""",
    r"""a Crystal-Ball fit per cell was not performed. Because the truth is built at
the PDG mass, the fitted response absorbs the radiation; Sec.~\ref{sec:fsr}
quantifies this.""", 'methods FSR tail')
rep_block(r"""\paragraph{Generator prior.} The second truth ensemble and the generator-level""",
          r"""than the triggered data, so after reweighting it populates only five of the 20
grid cells.""",
          r"""\paragraph{Generator prior and FSR kernel.} The generator samples are
quarkonia from the $^3S_1$ onia processes of \textsc{Pythia}~8.318
\cite{pythia83} with the decays forced to $\mu^+\mu^-$, and
$Z\to\mu^+\mu^-$ from a \textsc{MadGraph5\_aMC@NLO} \cite{mg5amc} matrix element
showered by \textsc{Pythia} and kept within $60<m_{\mu\mu}<120$~GeV. The prior
contains $300{,}000$ $J/\psi$, $270{,}805$ $\psi(2S)$, $17{,}262$
$\Upsilon(1S)$ and $87{,}655$ $Z$ pairs. It provides the generator-level $Z$
peak position; its quarkonium decays carry no QED radiation. It was also tried
as a second truth ensemble, importance-reweighted to the data in pair $p_T$, but
after the single-muon acceptance of the data it is too sparse to use
(Sec.~\ref{sec:instrument}). The FSR kernel comes from \textsc{Pythia}~8.318
with \texttt{HadronLevel:QED} switched on and the hard process off: a single
quarkonium is placed at central rapidity with $p_T$ of 2, 10 or 30~GeV and
decayed to $\mu^+\mu^-$, with $200{,}000$ decays per point. The kernel is the
distribution of $x=p^*_{\rm after}/p^*_{\rm before}$ for each muon in the
resonance rest frame; dressing a truth pair boosts it to its rest frame, scales
each muon's momentum by an independent draw of $x$, recomputes the energy and
boosts back.""", 'methods prior and kernel')

after = counts(s)
assert after == before, (before, after)
assert r'\ref{sec:twotruth}' not in s and s.count(r'\label{sec:fsr}') == 1
for bad in ('2.7\\%', 'about $42\\%$', '24/36', '12$--$31', '-0.046', 'four are fifty times', 'The second truth ensemble', '1.638'):
    assert bad not in s, bad
with open(P, 'w', encoding='utf-8', newline='\r\n') as fh:
    fh.write(s)
print('OK', len(log), 'edits', after)
