"""Round-4 writing edits to paper/main.tex (Claude, 2026-11-05).

Applies the approved draft docs/DRAFT_ROUND4_WRITING_2026-11-05.md (A-G) plus the
decisions on the DeepSeek F-task suggestions. Every replacement must match exactly
once (whitespace-tolerant); the script aborts without writing on any failure.
Run from the repository root:  py -3.10 tmp/claude_round4_writing_20261105.py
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
        sys.exit('FAIL %s: %d matches for %r' % (tag, len(m), old[:90]))
    s = s[:m[0].start()] + new + s[m[0].end():]
    log.append(tag)


def rep_block(start, end, new, tag):
    """Replace from the unique start anchor through the unique end anchor (inclusive)."""
    global s
    a = list(re.finditer(wpat(start), s))
    z = list(re.finditer(wpat(end), s))
    if len(a) != 1 or len(z) != 1 or a[0].start() > z[0].start():
        sys.exit('FAIL %s: start %d, end %d' % (tag, len(a), len(z)))
    s = s[:a[0].start()] + new + s[z[0].end():]
    log.append(tag)


def counts(t):
    return [t.count(k) for k in (r'\section{', r'\end{document}', r'\begin{figure', r'\begin{table', r'\begin{equation')]


before = counts(s)

# ---------------- A. abstract ----------------
rep_block(r'Fast simulation of a detector response normally requires paired',
          r'and the 40--200~GeV anchors lie outside the loss.',
          r"""Fast simulation of a detector response is normally trained on paired
truth--reconstruction samples from the simulation it replaces. We ask how much
of the dimuon response can be determined from data alone, using $74.6$ million
opposite-sign muon pairs from CMS 2012 open data and only the known masses of
the $J/\psi$, $\psi(2S)$, $\Upsilon(1S)$ and $Z$. The per-cell $J/\psi$ mass
widths identify a projection of the response, not its components. Linearised at
a reference response, the 19 usable anchor cells constrain the momentum scale
to $0.17\%$ and the resolution slope to $1.7$--$3.9\%$ of their reference
values --- the latter only through the three usable cells above 40~GeV, which
the trained model does not use --- while the azimuthal resolution is not
measured: its marginal uncertainty is several times its reference value at
either of two expansion points. Which cells are measured matters more than how
many: the best four come within a factor $1.13$ of the 19-cell floor and the
median four are fifty times worse. With the same width estimator, a
five-parameter analytic family and a 20,574-parameter network perform equally
(16/20 and 15/20 held-out slices), so the limit is information, not model
capacity. Training-seed scatter alone ($4.3\%$ per cell) is thirteen times the
quoted anchor error, so closure counts are an instrument reading rather than a
calibration. The results apply to muons with $p_T$ of 3.5--40~GeV.""", 'A abstract')

# ---------------- C. related work + Rochester wording ----------------
rep(r"""approach: the Rochester muon calibration extracts momentum scale and resolution
from $Z$ and $J/\psi$ line shapes under a smooth parameterisation""",
    r"""approach: the Rochester muon calibration extracts the momentum scale (and,
through additional smearing, the resolution) from $Z$ and $J/\psi$ line shapes
under a smooth parameterisation""", 'C rochester wording')
rep(r"""a discouraging background: blind deconvolution is non-identifiable for a
symmetric kernel against a symmetric truth \cite{delaigle2016}, and generic""",
    r"""a discouraging background: deconvolution converges slowly even when the error
distribution is known \cite{carroll1988}, blind deconvolution is
non-identifiable for a symmetric kernel against a symmetric truth
\cite{delaigle2016}, and generic""", 'C carroll')
rep(r"""detector violates by construction \cite{anm}.""",
    r"""detector violates by construction \cite{anm}.

The ATLAS calibration uses the same two resonances in the same way: $J/\psi$
line shapes constrain the low-$p_T$ resolution terms and the $Z$ the high-$p_T$
ones, with the parameters reported per $\eta$ region \cite{atlas2014,atlas2023};
CMS reports momentum scale and resolution from both resonances in its
muon-performance studies \cite{cmsmuon2018}. These calibrations correct a full
simulation and determine the parameters of a chosen parameterisation. The
question here is how much of a response the peaks determine at all, and which
kinematic regions carry that information. Generative fast simulation such as
FlashSim \cite{flashsim2024} and unbinned unfolding such as OmniFold
\cite{omnifold2020} are trained on paired simulation, which this analysis does
not use.""", 'C related work')

# ---------------- B. introduction results preview ----------------
rep_block(r"""The paper's four results are ordered by how little they depend""",
          r"""formed from the reconstructed pair recovers the
azimuthal resolution.""",
          r"""The results are ordered by how little they depend on the fitted model: the
resonance peaks identify a projection of the response in which the azimuthal
resolution is essentially unconstrained (Sec.~\ref{sec:fisher}); the precision
of that projection is set by which kinematic cells are measured, not by how many
(Sec.~\ref{sec:scaling}); a small analytic family matches a large network once
both are scored with the same width estimator (Sec.~\ref{sec:benchmark}); and
the closure test used to validate all of this is itself a few-percent
instrument (Secs.~\ref{sec:instrument} and~\ref{sec:twotruth}). What survives
is a mass-response projection valid for muon $p_T$ of 3.5--40~GeV
(Sec.~\ref{sec:boundary}).""", 'B intro preview')

# ---------------- data section ----------------
rep(r"""The sample carries the trigger acceptance implicitly, and no efficiency model is
available from it: the data-to-prior ratio used to test one survives in only 5,
17 and 185 events for $J/\psi$, $\psi(2S)$ and $\Upsilon(1S)$.""",
    r"""The sample carries the trigger acceptance implicitly, and no efficiency model is
used: the generator prior's pair-$p_T$ spectrum is so much softer than the
triggered data that an efficiency curve built as their ratio keeps only 5, 17
and 185 prior events for $J/\psi$, $\psi(2S)$ and $\Upsilon(1S)$.""", 'data efficiency sentence')
rep(r"""The $J/\psi$ contributes 12 usable shape anchors; $\psi(2S)$ and
$\Upsilon(1S)$ contribute 10 each and are held out by a code-level guard that
aborts if a held-out region is requested.""",
    r"""The $J/\psi$ has 19 usable anchors, of which the 12 with
$5<\overline{p_T}<40$~GeV enter the training loss; $\psi(2S)$ and
$\Upsilon(1S)$ contribute 10 each and are excluded from training. Every cell set
used in the paper is defined in Table~\ref{tab:cells}.""", 'D anchors count')
rep(r"""$0.00\%$ (range $-6.5\%$ to $+0.7\%$ over 15 cells)""",
    r"""$0.00\%$ (range $-6.5\%$ to $+0.7\%$ over the 15 low-$p_T$ cells with usable
fits in both binnings)""", 'D5 binning cells')
rep(r"""12 $J/\psi$ cells train in 80~s on an RTX~4080 Laptop GPU. The loss falls""",
    r"""12 $J/\psi$ cells train in about 80~s on a single GPU. The loss falls""", 'E gpu 1')
rep(r"""generalisation. This is a limitation, not a protocol choice we recommend.""",
    r"""generalisation.""", 'E self-negation 1')
rep(r"""$0.00029$ at $0.02$). The out-of-sample numbers are therefore honest
out-of-sample performance, not the result of a formally frozen protocol.""",
    r"""$0.00029$ at $0.02$).""", 'E self-negation 2')
rep_block(r"""A per-event encoder built by importance sampling the response has""",
          r"""encoder tests the inference, not the physics.""", '', 'E delete encoder')

# ---------------- G. section titles ----------------
for old, new in [
    (r'\subsection{The identified object is a projection}', r'\subsection{Identifiability of the response parameters}'),
    (r'\subsection{Which cells are measured matters more than how many}', r'\subsection{Dependence on the anchor-cell set}'),
    (r'\subsection{Model capacity is not the constraint}', r'\subsection{Analytic family versus network}'),
    (r'\subsection{The closure is a few-percent instrument}', r'\subsection{Precision of the closure test}'),
    (r'\subsection{The two truth ensembles disagree per cell}', r'\subsection{Comparison of two truth ensembles}'),
    (r'\subsection{The $Z$ is a validation, not an anchor}', r'\subsection{The $Z$ as a validation sample}'),
    (r'\subsection{No pair-level summary recovers the azimuthal resolution}', r'\subsection{Pair-level observables for the azimuthal resolution}'),
]:
    rep(old, new, 'G ' + new[12:40])

# ---------------- Fisher section ----------------
rep(r"""The $b$ constraint comes almost entirely
from the four 40--200~GeV cells:""",
    r"""The $b$ constraint comes almost entirely
from the three usable 40--200~GeV cells:""", 'F three cells')
rep(r"""At the fitted response point the same
procedure gives $0.12\%$, $1.87\%$, $107\%$ and $1090\%$, the last a factor
$2.8$ weaker.""",
    r"""At the fitted response point --- the
analytic family of Sec.~\ref{sec:benchmark} fitted to the 12 training anchors,
$(0.913\%,\,3.40\times10^{-4},\,3.25\times10^{-4})$ with an $|\eta|$ slope
$s=0.406$ in $a_0(1+s\eta^2)$ and $\sigma_\phi$ held at $10^{-4}$ --- the same
procedure gives $0.12\%$, $1.87\%$, $107\%$ and $1090\%$, the last a factor
$2.8$ weaker. Neither expansion point describes the measured cell pattern well
(Sec.~\ref{sec:discussion}), so these numbers are sensitivities, not
measurements. Restricted to the 12 training cells, which are all the delivered
network sees, $b$ is constrained only to $12\%$ at $\theta_0$ and $10\%$ at the
fitted point.""", 'F6 fitted point + 12 cells')

# ---------------- scaling section: drop npz ----------------
rep(r"""The median subset needs about 12 cells to come within a factor $1.4$ of
the floor, for both the npz and the analytic Jacobian.""",
    r"""The median subset needs about 12 cells to come within a factor $1.4$ of
the floor.""", 'E npz 1')
rep(r"""has condition number $4.65\times10^{3}$ with the measured per-cell
errors (analytic Jacobian), against $6.81\times10^{2}$ for the npz Jacobian
under a flat $1\%$ error and $2.99\times10^{3}$ for the npz Jacobian with the
measured errors; the four cells""",
    r"""has condition number $4.65\times10^{3}$ with the measured per-cell
errors; the four cells""", 'E npz 2')
rep(r"""the grey dashed line is the median for the npz Jacobian from
400 random subsets per count.""",
    r"""the grey dashed line is the median for a withdrawn finite-difference
Jacobian that drew a single angular shift per cell (400 random subsets per
count).""", 'E npz 3')

# ---------------- benchmark ----------------
rep(r"""\caption{The mass-response model against five baselines, all fitted on the 12
usable $J/\psi$ anchors and evaluated on the same held-out cells.""",
    r"""\caption{The mass-response model against five baselines, all fitted on the 12
training $J/\psi$ anchors (the identity and lookup rows are references, not
fits) and evaluated on the same held-out cells.""", 'D7 table I caption')
rep(r"""$J/\psi$ anchor. It passes every in-sample cell (14/14) and almost no held-out
one.""",
    r"""$J/\psi$ anchor. It passes every in-domain $J/\psi$ cell (14/14;
Table~\ref{tab:cells}) and almost no held-out one.""", 'D1 lookup caption')
rep(r"""memorises the training region and extrapolates not at all: 14/14 in-sample,
1/20 out-of-sample.""",
    r"""memorises the training region and extrapolates not at all: 14/14 in-domain,
1/20 out-of-sample.""", 'D1 lookup text')
rep(r"""paired pass difference is $-0.20$ with interval $[-0.50,+0.10]$, not significant
at 20 cells,""",
    r"""paired pass difference between the network's and the family's histogram rows
(11/20 against 15/20) is $-0.20$ with interval $[-0.50,+0.10]$, not significant
at 20 cells,""", 'F7 pass diff rows')
rep(r"""Gaussian to a few percent: over the 13 anchor cells the skewness runs from""",
    r"""Gaussian to a few percent: over the 13 cells of the Gaussianity set
(Table~\ref{tab:cells}) the skewness runs from""", 'D4 gaussianity')

# ---------------- closure ----------------
rep(r"""$J/\psi$ & 16 & 15 & 10 & $1.014$ & trained \\""",
    r"""$J/\psi$ & 16 & 15 & 10 & $1.014$ & 12 trained, 4 in-domain \\""", 'D2 table II')
rep(r"""In the 16-cell training domain the per-cell seed scatter has a
median of $4.3\%$ (about thirteen times the quoted per-cell error)""",
    r"""In the 16 low-$p_T$ $J/\psi$ cells (12 training and four in-domain) the
per-cell seed scatter has a median of $4.3\%$ (about thirteen times the quoted
per-cell anchor error)""", 'D3 seed cells')
rep_block(r"""The global peak shape is not a clean model metric. Inside $\pm60$~MeV of the""",
          r"""$1$--$2\%$ level.""",
          r"""The global peak shape gives no independent test of the model. Inside
$\pm60$~MeV of the peak the model's peak lies $2.1$--$6.0$~MeV below the data's,
depending on the estimator. The model's global FWHM, $68.6$~MeV, is within
$1.3$--$1.6\%$ of the data's signal FWHM from per-cell background subtraction
($67.5$--$67.7$~MeV). A global sideband subtraction returns
$60.8$--$64.2$~MeV, but its $|m-m_{J/\psi}|>60$~MeV sidebands still contain
the signal tails of the forward cells, and in a known-signal injection it is
biased low by $4.9$--$7.5\%$ while the per-cell estimator is within $0.8\%$.""", 'E1 FWHM compressed')
rep_block(r"""Two attempts to score the full distribution are withdrawn.""",
          r"""degenerate, and neither treatment measures the model.""",
          r"""A gauge on the full distribution is not quoted: with this data set the
background and the signal tail are degenerate.""", 'E withdrawn gauges')
rep(r"""Of the 20 $J/\psi$ cells only five
have enough prior events after reweighting""",
    r"""Of the 20 grid cells only five
have enough prior events after reweighting""", 'D10 five of 20')
rep(r"""the response rather than at its overall level. This was initially read as a
deficit in the response's $\eta$ slope; the next measurement rejects that
reading.""",
    r"""the response rather than at its overall level.""", 'E history sentence')
rep_block(r"""Fitting $\log(\sigma_{\rm sim}/\sigma_{\rm data})$ against $|\eta|$ across the""",
          r"""is not a measurement of model quality in any cell-resolved
sense.""",
          r"""Fitting $\log(\sigma_{\rm sim}/\sigma_{\rm data})$ against $|\eta|$ gives
opposite slopes for the two ensembles, $+0.124\pm0.045$ and $-0.046\pm0.016$,
but the training/closure estimator mismatch alone produces $+0.118\pm0.021$ on
the 12 training cells, so the per-cell pattern cannot locate the error in the
response. What survives is the aggregate: the two ensembles give 21/36 and
24/36, and neither is independent.""", 'E slopes compressed')
rep(r"""$\Upsilon(1S)$ are blocked from the training set by a code-level guard, so their
bands are genuine extrapolations.""",
    r"""$\Upsilon(1S)$ are excluded from training, so their bands are genuine
extrapolations.""", 'E guard fig4')

# ---------------- Z section ----------------
rep_block(r"""The extracted \textquotedblleft{}Gaussian\textquotedblright{} width depends on the assumed line shape.""",
          r"""807~MeV gives a $70\%$ excess, but that value is not an independent resolution
measurement.""",
          r"""The extracted Gaussian width depends on the assumed line shape. A prior-based
deconvolution of the window returns $1372\pm2$~MeV at
$\chi^2/\mathrm{ndf}=3.56$ and a fixed-PDG-width Voigt fit $1477\pm2$~MeV at
$\chi^2/\mathrm{ndf}=14.6$; we take 1372~MeV as nominal and the $7\%$
difference as the line-shape systematic. A free-width Voigt fit returns
$\gamma=4.00$~GeV, $60\%$ above the PDG value \cite{pdg2022}, with a Gaussian
part of 828~MeV; it is not a resolution measurement.""", 'E17 Z compressed + F9')
rep(r"""The gains are three, five and one slices, inside the
seed spread, and does not make""",
    r"""The gains are three, five and one slices, inside the
seed spread, and do not make""", 'grammar does->do')

# ---------------- coverage section ----------------
rep(r"""in the same bins the $Z$
total width is 1668--2187~MeV, 40--46 times the $J/\psi$ width (a $\sigma/\mu$
ratio of $1.35$--$1.56$)""",
    r"""in the same bins the $Z$
total width is 1668--2187~MeV, 40--46 times the $J/\psi$ widths measured at
matched $p_T$ (37.4, 41.2 and 55.0~MeV; a $\sigma/\mu$ ratio of
$1.35$--$1.56$)""", 'F8 option A')
rep(r"""In the same $(|\eta|,p_T)$ bin the $Z$ total width is $40$--$46$ times the
$J/\psi$ width;""",
    r"""In the same $(|\eta|,p_T)$ bin the $Z$ total width is $40$--$46$ times the
matched-$p_T$ $J/\psi$ width given in the text;""", 'F8 table caption')
rep(r"""pair $p_T$, which changes by an rms of $0.3\%$ in a toy check.""",
    r"""pair $p_T$, which scales by $m_{\rm PDG}/m$, an rms change of $1.6\%$ over the
$\pm150$~MeV $J/\psi$ window.""", 'F3 data pT change')
rep(r"""A model that inverts the construction passes by design, which
is why the per-event encoder is close to the identity.""",
    r"""A model that inverts the construction passes by design.""", 'E encoder ref')

# ---------------- discussion ----------------
rep(r"""depend on the model. A set of narrow resonance peaks constrains a projection of
the dimuon response, not the response itself; on 20 conditional mass spectra the
four-parameter projection has no null direction, and the direction it constrains
worst is the azimuthal smearing.""",
    r"""depend on the model. A set of narrow resonance peaks constrains a projection of
the dimuon response, not the response itself; on 19 usable conditional mass
spectra the momentum terms are constrained and the azimuthal smearing is not
measured.""", 'E null direction discussion')
rep_block(r"""The $0.64\%$ bound is not a negligible perturbation.""",
          r"""not that the violation is known to be small.""",
          r"""The $0.64\%$ bound is not negligible for this model: injecting an event-level
multiplicative $p_T$ scale of that amplitude ($\rho=4.1\times10^{-5}$) into the
fitted response, without retraining, moves the closure from 21/36 to 2/36, and
at $6.4\%$ ($\rho=4.1\times10^{-3}$) to 0/35 (one of the 36 slices is not
evaluated in that run). A $0.64\%$ common scale adds about 20~MeV at the
$J/\psi$ and 60~MeV at the $\Upsilon(1S)$, the resolution scale itself. Because
the model was not retrained, this shows that the closure is sensitive to such a
violation, not that the violation is small in the data.""", 'E common mode compressed')
rep(r"""Within this ntuple the generator prior populates
only five of the twenty $J/\psi$ cells after reweighting""",
    r"""Within this ntuple the generator prior populates
only five of the twenty grid cells after reweighting""", 'D10 discussion')
rep(r"""a data or simulation calibration: the reference response is excluded by the
cell-wise widths (Pearson $0.29$), while""",
    r"""a data or simulation calibration: the reference response does not describe
the cell-wise widths --- it predicts a forward-to-central width ratio of
$0.98$--$1.01$ where the data give $2.2$--$2.5$, and puts only 4 of 19 cells
within $10\%$ --- while""", 'F6 Pearson replaced')

# ---------------- D. Methods ----------------
rep(r"""12 $J/\psi$ cells train in 80~s on an RTX~4080 Laptop GPU. There is no""",
    r"""12 $J/\psi$ cells train in about 80~s on a single GPU. There is no""", 'E gpu 2')
rep(r"""back. This preserves the decay angles and hits the target mass, but it does not
preserve the pair $p_T$;""",
    r"""back. This preserves the pair velocity and the decay angles and hits the target
mass, while the pair $p_T$ scales by $m_{\rm PDG}/m$;""", 'F3 methods pseudo-truth')
rep_block(r"""\paragraph{Anchor measurement.} In each cell the mass distribution is fitted""",
          r"""criterion removes seven of the ten $Z$ slices.

\paragraph{Pseudo-truth.}""",
          r"""\paragraph{Cell sets.} Table~\ref{tab:cells} defines every cell set used in
the paper.

\begin{table*}[t]
\centering
\small
\begin{tabular}{@{}llcl@{}}
\toprule
set & definition & cells & used for \\
\midrule
grid & four $\overline{|\eta|}$ bins $\times$ five $\overline{p_T}$ bins & 20 & anchor table \\
usable $J/\psi$ anchors & grid without $1.8<\overline{|\eta|}<2.4$, $40<\overline{p_T}<200$~GeV & 19 & Fisher analysis, cell scaling \\
training cells & $5<\overline{p_T}<40$~GeV, all $\overline{|\eta|}$ & 12 & training loss \\
$J/\psi$ closure slices & $3.5<\overline{p_T}<40$~GeV, all $\overline{|\eta|}$ & 16 & closure (12 trained, 4 in-domain) \\
closure slices & 16 $J/\psi$, 10 $\psi(2S)$, 10 $\Upsilon(1S)$ & 36 & closure \\
held-out benchmark & 10 $\psi(2S)$, 10 $\Upsilon(1S)$ & 20 & Table~\ref{tab:benchmark} \\
in-domain benchmark & training cells and the two $3.5$--$5$~GeV cells with $\overline{|\eta|}>1.2$ & 14 & anchor lookup \\
Gaussianity set & training cells and the $3.5$--$5$~GeV cell with $0.6<\overline{|\eta|}<1.2$ & 13 & line-shape moments \\
\bottomrule
\end{tabular}
\caption{Cell sets. A cell is one bin of the mean single-muon kinematics; a slice
is one cell in one resonance window.}
\label{tab:cells}
\end{table*}

\paragraph{Anchor measurement.} In each cell the dimuon mass histogram is
fitted over a fixed window --- $2.60$--$3.55$~GeV for the $J/\psi$ in
$0.5$~MeV bins, $3.50$--$4.05$~GeV for the $\psi(2S)$ and $9.10$--$9.86$~GeV
for the $\Upsilon(1S)$ in $1$~MeV bins, and $76$--$106$~GeV for the $Z$ in
$20$~MeV bins --- with a Gaussian (a Voigt profile for the $Z$) plus a quadratic
background $b_0+b_1d+b_2d^2$, $d=m-m_{\rm centre}$. The quadratic is required
because under the $Z$ the Drell--Yan spectrum falls fast enough that a linear
background biases the peak position. The final-state-radiation tail below the
peak is not modelled separately; it is shared between the Gaussian and the
background. Its effect is bounded by the background-order variation of the
fitted width (Sec.~\ref{sec:setup}) and by the background-subtracted yield
beyond $3\sigma$, which lies between $-2.4\%$ and $+0.3\%$ of the peak yield in
the 19 usable $J/\psi$ cells; a Crystal-Ball fit per cell was not performed. A
cell is usable when the fit converges, $\sigma_{\rm err}/\sigma<0.25$, the
peak yield exceeds 200 and the fitted peak is compatible with the PDG mass; the
last criterion removes seven of the ten $Z$ slices. All muon multiplicities are
kept, and no muon identification is available in the reduced ntuple, so the
response is that of the NanoAOD muon candidates, not of an identified-muon
selection.

\paragraph{Width estimators.} Three width estimators appear, and every
comparison states which is used. The \emph{anchor fit} is the data-side fit
described above. The \emph{histogram fit} applies the same Gaussian plus
quadratic background, over the same window and binning, to the simulated and the
data histograms of a slice; it starts from five initial widths between $0.4\%$
and $6\%$ of the mass, keeps the solution with the smallest residual, bounds
$\sigma$ below $0.15\,m$ and requires at least 300 entries. The
\emph{soft-core width}, used in the training loss, is computed on the simulated
masses $m_i$ of a cell without a fit:
\begin{equation}
w_i=e^{-(m_i-m_{\rm PDG})^2/2h^2},\quad
\mu=\frac{\sum_i w_im_i}{\sum_i w_i},\quad
V=\frac{\sum_i w_i(m_i-\mu)^2}{\sum_i w_i},\quad
\sigma_{\rm soft}=\sqrt{\frac{V h^2}{h^2-V}},
\end{equation}
with a fixed $h=0.03\,m_{\rm PDG}$ ($93$~MeV at the $J/\psi$). For a Gaussian of
width $\sigma$ centred at $m_{\rm PDG}$ the weighted variance is
$V=\sigma^2h^2/(\sigma^2+h^2)$, so $\sigma_{\rm soft}=\sigma$ exactly; tails
beyond $h$ are down-weighted, which makes $\sigma_{\rm soft}$ a core width. The
estimators agree on a Gaussian and differ on a peak with tails, which is why the
closure is reported under two of them.

\paragraph{Generator prior.} The second truth ensemble and the generator-level
$Z$ peak position come from \textsc{Pythia}~8.318: quarkonia from its
minimum-bias onia production with the decays forced to $\mu^+\mu^-$, and
$Z/\gamma^*\to\mu^+\mu^-$ from single-boson production with
$60<\hat m<120$~GeV. The prior contains $300{,}000$ $J/\psi$,
$270{,}805$ $\psi(2S)$, $17{,}262$ $\Upsilon(1S)$ and $87{,}655$ $Z$ pairs. It is
used in two places only: as a second truth ensemble, importance-reweighted to
the data in pair $p_T$ (the quarkonia need weights of 4--13, the $Z$ none), and
for the generator-level $Z$ peak. Its quarkonium kinematics are much softer
than the triggered data, so after reweighting it populates only five of the 20
grid cells.

\paragraph{Pseudo-truth.}""", 'D methods cell table + anchor + estimators + prior')

# ---------------- bibliography ----------------
new_bib = Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/snippets/new_bibitems.tex').read_text(encoding='utf-8')
new_bib = '\n'.join(l for l in new_bib.splitlines() if not l.lstrip().startswith('%')).strip()
rep(r"""\end{thebibliography}""", new_bib + '\n' + r'\end{thebibliography}', 'C bibitems')

after = counts(s)
expect = [before[0], before[1], before[2], before[3] + 1, before[4] + 1]
if after != expect:
    sys.exit('FAIL structure: before %s after %s expected %s' % (before, after, expect))
for key in ('atlas2014', 'atlas2023', 'cmsmuon2018', 'flashsim2024', 'omnifold2020', 'carroll1988'):
    if s.count(r'\cite{' + key) + s.count(',' + key) < 1 or s.count(r'\bibitem{' + key + '}') != 1:
        sys.exit('FAIL citation ' + key)
for lab in ('tab:cells', 'sec:fisher', 'sec:scaling', 'sec:benchmark', 'sec:instrument', 'sec:twotruth', 'sec:boundary', 'sec:discussion', 'sec:setup'):
    if (r'\label{' + lab + '}') not in s:
        sys.exit('FAIL missing label ' + lab)
P.write_text(s, encoding='utf-8')
print('OK', len(log), 'edits; structure', before, '->', after)
for t in log:
    print('  ', t)
