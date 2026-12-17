from pathlib import Path
import sys

p = Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
orig = s

def rep(old, new, label, count=1):
    global s
    n = s.count(old)
    if n != count:
        print(f"FAIL {label}: found {n}, expected {count}")
        sys.exit(2)
    s = s.replace(old, new, count)
    print(f"OK {label}")

def replace_between(start, end, new, label):
    global s
    i = s.find(start)
    if i < 0:
        print(f"FAIL {label}: start not found")
        sys.exit(2)
    j = s.find(end, i)
    if j < 0:
        print(f"FAIL {label}: end not found")
        sys.exit(2)
    j += len(end)
    s = s[:i] + new + s[j:]
    print(f"OK {label}")

# 1) Abstract
abstract = r"""\noindent
Fast simulation of a detector response normally requires paired
truth--reconstruction samples from full simulation, which couples every downstream
analysis to that simulation. We ask how much of the dimuon response can be learned
from real CMS open data using only exactly known resonance masses, with no paired
samples. Two mass peaks constrain a projection of the response, not its momentum
and angular components separately. A four-parameter analysis of 20 conditional
mass spectra has no null direction, but its weakest combination is determined
about 96 times worse than the best; that direction is $99.6\%$ azimuthal smearing,
to which a back-to-back pair is blind by symmetry. For the per-cell core width,
the limit is anchor information rather than model capacity: on 12 $J/\psi$
anchors, a five-parameter Rochester-form family passes 16/20 held-out slices
(80\%) against 11/20 (55\%) for a 20,559-parameter conditional density network,
with a 14.4$\times$ lower mean squared log-ratio; the paired pass-fraction
difference is not significant at 20 cells. The delivered network closes 21/36
slices within 10\%, 10/36 at $2\sigma$, and reaches 96\%, 94\% and 98\% of the
measured headroom on the KS, Wasserstein and core-width gauges in a $\pm50$~MeV
pure-signal window. Its global mass peak is 14\% wider in FWHM. The result is a
mass-response projection, not a full detector response: the truth is reconstructed
from the same pairs, acceptance and trigger are not independently modeled, and
azimuthal resolution, tails and event-level common mode remain unrecoverable from
reconstructed pairs. We report that boundary rather than a single accuracy number."""
replace_between(r"\begin{abstract}", r"\end{abstract}", r"\begin{abstract}" + "\n" + abstract + "\n" + r"\end{abstract}", "abstract")

# 2) Author line (still a placeholder; no author names were supplied)
rep(r"\author{[author list to be completed]}",
    r"\author{Author list and affiliations to be completed before submission}",
    "author placeholder")

# 3) Citations
rep("the Rochester muon momentum calibration, which uses",
    r"the Rochester muon momentum calibration \citep{rochester2012}, which uses",
    "Rochester citation")
rep(r"60\% above the PDG value, while fixing",
    r"60\% above the PDG value \citep{pdg2022}, while fixing",
    "PDG citation")
rep(r"\paragraph{Dataset and selection.} The analysis uses the CMS Run2012 double-muon" + "\n" + r"primary dataset in the open-data release, $61{,}540{,}413$ events.",
    r"\paragraph{Dataset and selection.} The analysis uses the CMS Run2012 double-muon" + "\n" + r"primary dataset in the open-data release \citep{cmsopendata}, recorded with the CMS detector \citep{cmsdetector}, $61{,}540{,}413$ events.",
    "CMS citations")

# 4) Intro baseline block
intro = r"""A Rochester-style smooth calibration, fitted on our own anchors with the same
information, is therefore the baseline this work has to beat. On the common
20-cell width benchmark, the five-parameter family passes 16/20 (80\%) against
11/20 (55\%) for the network, with a $14.4\times$ lower mean squared log-ratio;
the paired pass-fraction difference is not significant at 20 cells. The
comparison is on the per-cell core width, not the full mass lineshape, which
Section~\ref{sec:boundary} shows cannot separate the single-muon momentum and
angular resolutions; it is therefore not a ranking of the full response."""
replace_between("A Rochester-style smooth calibration, fitted on our own anchors with the same",
                "so the margin is indicative rather than a like-for-like ranking.",
                intro, "intro baseline block")

# 5) Rochester section block
roch = r"""The calibration this work has to beat is the analytic form used by muon $p_T$
calibrations, $\sigma(p_T)/p_T=\sqrt{a(\eta)^2+(b\,p_T)^2}$ with
$a(\eta)=a_0(1+s\,\eta^2)$, plus separate angular widths \citep{rochester2012}.
Fitted on the same 12 $J/\psi$ anchors, with the same loss, truth construction and
tail budget (\texttt{rochester\_baseline.json}), its five parameters pass 16/20
common held-out cells (80\%) against 11/20 (55\%) for the network; the mean
squared log-ratio is $0.0080$ against $0.117$, a factor $14.4$. The paired
pass-fraction difference is not significant at 20 cells. Three caveats remain:
the family is fitted to our own anchors rather than the published CMS tune; the
benchmark uses 20 common cells; and the statistic is the per-cell core width, not
the full mass lineshape. The lineshape cannot separate single-muon momentum and
angular resolutions (\S\ref{sec:boundary}), so this is not a ranking of the full
response. What the exercise does establish is that the degeneracy is not an
artefact of our model: left free, the analytic family drove the azimuthal width to
about $1.3\times10^{-5}$~rad (0.013~mrad) and absorbed the loss in the momentum
term, the same trade-off measured directly in Fig.~\ref{fig:boundary}."""
replace_between("The calibration this work has to beat is the analytic form used by muon $p_T$",
                "the measurement that would separate the two families.",
                roch, "Rochester section block")

# 6) Prior-route caveat
prior = r"""Trained on the unweighted prior the closure collapses; with pair-$p_T$
reweighting the prior arm closes 24/36, three more than the delivered arm's
21/36 (\texttt{two\_truth\_routes.json}). Because the reweighted truth is no
longer purely generator level, we use it only as a cross-check."""
replace_between("Trained on the unweighted prior the closure collapses; with acceptance",
                "so no number from it is quoted.",
                prior, "prior route block")

# 7) Methods loss scale
methods_old = r"""\mathcal{L}=\Big[\log\frac{\sigma_{\rm sim}}{\sigma_{\rm meas}}\Big]^2
+W_\mu\Big[\frac{\mu_{\rm sim}-\mu_{\rm meas}}{\sigma_{\rm meas}}\Big]^2,
\qquad W_\mu=1,
\]
summed over cells whose simulated pair count exceeds $1500$. $\sigma_{\rm sim}$ and
$\mu_{\rm sim}$ are the de-biased core width and peak of the simulated mass
distribution in that cell, computed in a soft window of $3\%$ of the resonance
mass; $\sigma_{\rm meas}$ and $\mu_{\rm meas}$ come from the anchor fit. Cells
whose shape ladder is not clean contribute only the position term."""
methods_new = r"""\mathcal{L}=\Big[\log\frac{\sigma_{\rm sim}}{\sigma_{\rm meas}}\Big]^2
+W_\mu\Big[\frac{\mu_{\rm sim}-\mu_{\rm meas}}{s_\mu}\Big]^2,
\qquad W_\mu=1,
\]
summed over cells whose simulated pair count exceeds $1500$. $\sigma_{\rm sim}$ and
$\mu_{\rm sim}$ are the de-biased core width and peak of the simulated mass
distribution in that cell, computed in a soft window of $3\%$ of the resonance
mass; $\sigma_{\rm meas}$ and $\mu_{\rm meas}$ come from the anchor fit. Here
$s_\mu=45$~MeV is a fixed peak scale. The anchor fits resolve the peak to about
2~MeV, so the peak term is deliberately weaker than the width term; it prevents a
skewed tail from buying width by moving the peak, without over-constraining the
position. Cells whose shape ladder is not clean contribute only the position term."""
rep(methods_old, methods_new, "methods loss scale")

# 8) Data availability
data_old = r"""\section*{Data and code availability}
The analysis runs on the public CMS Run2012 open data. The derived pair-level
dataset (19 shards), the anchor table, the model checkpoints and the scripts that
regenerate every figure and number are kept in the analysis repository; they have
not yet been deposited in a public archive, and no statement of public release is
made here."""
data_new = r"""\section*{Data and code availability}
The primary data are the CMS Run2012 DoubleMuParked dataset, available from the
CERN Open Data Portal under DOI 10.7483/OPENDATA.CMS.IQLN.DBT8
\citep{cmsopendata}. The derived pair-level dataset (19 shards), the anchor table,
the model checkpoints and the scripts that regenerate every figure and number are
kept in the analysis directory; they have not yet been deposited in a public
archive, and no public-release claim is made here."""
rep(data_old, data_new, "data availability")

# 9) Bibliography
if s.count(r"\begin{thebibliography}{9}") != 1:
    print("FAIL bibliography begin")
    sys.exit(2)
s = s.replace(r"\begin{thebibliography}{9}", r"\begin{thebibliography}{99}", 1)
bib = r"""\bibitem{cmsdetector} CMS Collaboration, \textquotedblleft The CMS experiment at the CERN LHC\textquotedblright,
JINST 3 (2008) S08004, doi:10.1088/1748-0221/3/08/S08004.
\bibitem{cmsopendata} CMS Collaboration, \textquotedblleft DoubleMuParked primary dataset sample
in RAW format from RunB of 2012\textquotedblright, CERN Open Data Portal (2019),
doi:10.7483/OPENDATA.CMS.IQLN.DBT8.
\bibitem{pdg2022} R.~L.~Workman \emph{et al.} (Particle Data Group),
\textquotedblleft Review of Particle Physics\textquotedblright, PTEP 2022, 083C01 (2022),
doi:10.1093/ptep/ptac097.
\bibitem{rochester2012} A.~Bodek \emph{et al.},
\textquotedblleft Extracting muon momentum scale corrections for hadron collider experiments\textquotedblright,
Eur.\ Phys.\ J.\ C 72 (2012) 2194, doi:10.1140/epjc/s10052-012-2194-8,
arXiv:1208.3710.
\end{thebibliography}"""
if s.count(r"\end{thebibliography}") != 1:
    print("FAIL bibliography end")
    sys.exit(2)
s = s.replace(r"\end{thebibliography}", bib, 1)

p.write_text(s, encoding="utf-8")
print("WROTE", p, "chars", len(s), "from", len(orig))

for bad in ["not re-derived", "35 versus 36", "0.022~mrad"]:
    print("BADCOUNT", bad, s.count(bad))
a = s.find("begin{abstract}") + len("begin{abstract}")
b = s.find("end{abstract}", a)
print("ABSTRACT_WORDS", len(s[a:b].split()))
