"""Round-6 text fixes from the Astra review (Claude, 2026-11-06).

Wording and factual corrections only; the protocol-dependent items (M1 Table I,
Eq. 2, "same loss" statements) are left for the DeepSeek round-6 task.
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


def counts(t):
    return [t.count(k) for k in (r'\section{', r'\end{document}', r'\begin{figure', r'\begin{table', r'\begin{equation')]


before = counts(s)

# --- abstract (C7, C13, M1 wording, S3) ---
rep(r"""can be determined from data alone, using""",
    r"""can be determined without paired simulation, using""", 'C7 data alone')
rep(r"""--- $b$ only through the three usable""", r"""--- $b$ mainly through the three usable""", 'C13 only->mainly')
rep(r"""network perform equally on the held-out resonances""",
    r"""network show no detectable difference on the held-out resonances""", 'M1 perform equally')
rep(r"""The results apply to muons with $p_T$ of 3.5--40~GeV.""",
    r"""The results apply to muon pairs whose mean muon $p_T$ is 3.5--40~GeV.""", 'S3 abstract domain')

# --- introduction (C2/S6, C5, S3) ---
rep(r"""Neither supplies a pair-level response kernel trained
without pairs.""",
    r"""OTUS in particular learns a conditional detector response from unpaired
samples \cite{otus2021}. The question addressed here is different: which
components of such a response real collision data can determine, for muons,
with resonance masses as the only external input.""", 'C2 OTUS positioning')
rep(r"""identifiability of additive-noise models rests on conditions on the noise that a
detector violates by construction \cite{anm}.""",
    r"""identifiability results for additive-noise models rest on conditions on the
noise that are not established for a detector response \cite{anm}.""", 'C5 anm')
rep(r"""muon-performance studies \cite{cmsmuon2018}.""",
    r"""muon-performance studies \cite{cmsmuon2012,cmsmuon2018}.""", 'S6 cite 7 TeV')
rep(r"""is a mass-response projection valid for muon $p_T$ of 3.5--40~GeV""",
    r"""is a mass-response projection valid for muon pairs with mean muon $p_T$ of
3.5--40~GeV""", 'S3 intro domain')

# --- model section (E11, E13) ---
rep(r"""makes a non-finite output unreachable rather than merely unlikely.""",
    r"""bounds every output for finite inputs and finite network parameters, rather
than making extreme values merely unlikely.""", 'E11 non-finite')
rep(r"""which is the checkpoint kept; keeping the minimum-loss step is a form of early
stopping on the training loss.""",
    r"""which is the checkpoint kept: all 700 steps are run and the checkpoint is
selected on the training loss.""", 'E13 early stopping')

# --- Fig. 1 cross-reference (E4) ---
rep(r"""dominated by the tail mismatch discussed in Sec.~\ref{sec:instrument}.}""",
    r"""dominated by the tail mismatch discussed in Sec.~\ref{sec:floor}.}""", 'E4 fig1 ref')
rep(r"""\subsection{Scoring against a measured floor}""",
    r"""\subsection{Scoring against a measured floor}
\label{sec:floor}""", 'E4 label')

# --- Fisher section (E9) ---
rep(r"""in the opening angle, with a coefficient proportional to that angle; it is
small not because the dependence is second order but because""",
    r"""in the azimuthal difference: for a small opening angle $\Delta\phi$ at equal
pseudorapidity the relative mass shift is about $\delta(\Delta\phi)/\Delta\phi$.
It is small not because the dependence is second order but because""", 'E9 angle coefficient')

# --- best four (E1): first cell is 5-8 GeV, as in best_subsets.json ---
rep(r"""The best four are the cells with $0<\overline{|\eta|}<0.6$, $3.5<\overline{p_T}<5$~GeV;""",
    r"""The best four are the cells with $0<\overline{|\eta|}<0.6$, $5<\overline{p_T}<8$~GeV;""", 'E1 best four')

# --- benchmark (E7, S2) ---
rep(r"""a median anchor error of $0.35\%$), while the family""",
    r"""a median anchor error of $0.35\%$ over the 19 usable cells), while the family""", 'E7 anchor err set')
rep(r"""A width
is therefore a near-sufficient summary of the core, and a shape-matching
objective has almost nothing left to fit there.""",
    r"""Within these limits a width is an efficient summary of the core, but the
moments alone do not show that a shape-matching objective would gain nothing
there.""", 'S2 near-sufficient')

# --- closure precision (S4) ---
rep(r"""A closure
of this form therefore carries an intrinsic bias of order $3\%$ in the median
cell and up to $64\%$ in the worst, which no model can remove.""",
    r"""A closure
of this form is therefore sensitive to the truth ensemble at the level of $3\%$
in the median cell and up to $64\%$ in the worst of the cells with prior
coverage, which lie mostly at the lowest $\overline{p_T}$; this is a
sensitivity, not a bias established against a known truth.""", 'S4 intrinsic bias')

# --- generator-truth arm (E3) ---
rep(r"""where its widths are $12$--$31\%$ above the measured ones in the
six $|\eta|>1.8$ cells (closure ratios 0.76--0.89)""",
    r"""where the measured widths exceed its widths by $12$--$31\%$ in the
six $|\eta|>1.8$ cells (closure ratios 0.76--0.89)""", 'E3 direction')

# --- Z section (M3, E10) ---
rep(r"""It is not a resolution anchor: its natural width is
comparable to the resolution it would be measuring.""",
    r"""It is not used as a resolution anchor here: its natural width is
comparable to the resolution it would be measuring, which makes any extracted
resolution depend on the modelled line shape.""", 'M3 not an anchor')
rep(r"""so no amount of statistics makes its line width a detector
measurement.""",
    r"""so its observed line width cannot be read directly as a detector
resolution.""", 'M3 no amount of statistics')
rep(r"""we take 1372~MeV as nominal and the $7\%$
difference as the line-shape systematic.""",
    r"""we take 1372~MeV as nominal and their $7\%$
difference, relative to the fixed-width value, as the line-shape systematic.""", 'E10 7% denominator')
rep(r"""At generator level its peak sits at
$90.79$~GeV, against $90.81$~GeV measured in data, a $0.02\%$ difference; the
$0.42\%$ offset from the PDG mass is therefore a QED-final-state-radiation
effect rather than a detector momentum-scale bias, without invoking any detector
assumption. This check is what licenses treating the $0.42\%$ mass offset as
photon radiation rather than as an unknown scale error.""",
    r"""At generator level, with final-state
radiation, the median dimuon mass is $90.79$~GeV; the peak position fitted in
data is $90.81$~GeV. The two are different estimators of an asymmetric line
shape, so their $0.02\%$ agreement is consistent with the $0.42\%$ offset from
the PDG mass being mostly final-state radiation, but does not by itself exclude
a detector momentum-scale bias of that order.""", 'M3 FSR median vs fit')

# --- Fig. 4 caption (E5, E6) ---
rep(r"""$\psi(2S)$ and
$\Upsilon(1S)$ are excluded from training, so their bands are genuine
extrapolations.""",
    r"""$\psi(2S)$ and
$\Upsilon(1S)$ are held-out resonances; of the 16 $J/\psi$ slices, 12 are
training cells and four are in-domain cells not used in training.""", 'E5/E6 fig4 caption')

# --- discussion (S1, E8, S4) ---
rep(r"""The common-mode bound is model independent and worth stating because""",
    r"""The common-mode bound does not depend on the $p_T$ and $\eta$ parameterisation
and is worth stating because""", 'S1 model independent')
rep(r"""any usable cell is $0.638\%$, in $\Upsilon(1S)$, so $\sigma_{\rm cm}<0.64\%$.""",
    r"""any usable cell is $0.638\%$, in $\Upsilon(1S)$, so $\sigma_{\rm cm}<0.64\%$,
assuming the common fluctuation adds in quadrature to a Gaussian core; this is
an estimate, not a constructed confidence limit.""", 'S1 assumption')
rep(r"""floor is the precision of the worst anchor rather than the number of cells.""",
    r"""floor is set by the precision and kinematic reach of the anchors rather than by
their number.""", 'E8 worst anchor')
rep(r"""test itself has a measurable intrinsic bias:""",
    r"""test itself is measurably sensitive to its truth ensemble:""", 'S4 discussion')

# --- M2 wording ---
rep(r"""$1.4\%$ ($\Upsilon(1S)$); this is carried in the anchor
uncertainty.""",
    r"""$1.4\%$ ($\Upsilon(1S)$); this variation is not included in the per-cell
fit errors used below and is a systematic on the anchor widths.""", 'M2 carried')
rep(r"""The quadrature is approximate because the terms are
correlated, so this is a bound rather than a covariance, and 19/36 is not a
precise exclusion count.""",
    r"""The quadrature treats correlated terms as independent; for positively
correlated terms it underestimates the total, so it is neither a covariance nor
a bound, and 19/36 is a descriptive count, not an exclusion.""", 'M2 bound')

# --- bibliography (S6) ---
rep(r"""\bibitem{cmsmuon2018}""",
    r"""\bibitem{cmsmuon2012} CMS Collaboration, \textquotedblleft{}Performance of CMS muon reconstruction
in pp collision events at $\sqrt{s}=7$~TeV\textquotedblright{}, JINST \textbf{7} (2012) P10002,
arXiv:1206.4071.

\bibitem{cmsmuon2018}""", 'S6 bibitem')

after = counts(s)
assert after == before, (before, after)
for lab in ('sec:floor',):
    assert s.count(r'\label{' + lab + '}') == 1
with open(P, 'w', encoding='utf-8', newline='\r\n') as fh:
    fh.write(s)
print('OK', len(log), 'edits')
