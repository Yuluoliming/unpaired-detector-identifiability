import pathlib, re

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

# ---------------------------------------------------------------- new abstract
i0 = s.index("\\begin{abstract}")
i1 = s.index("\\end{abstract}") + len("\\end{abstract}")
ABSTRACT = r"""\begin{abstract}
\noindent
Fast simulation of a detector response normally requires paired
truth--reconstruction samples from full simulation, which couples every downstream
analysis to that simulation. We ask how much of the dimuon response can be learned
from real CMS open data using only quantities that are known exactly --- the
resonance masses --- with no paired samples at all.

Two mass peaks constrain a \emph{projection} of the response, not its momentum and
angular components separately. A four-parameter analysis of 20 conditional mass
spectra has no null direction, but one combination is determined about 113 times
worse than the best, and that direction is $99.6\%$ azimuthal smearing, to which a
back-to-back pair is blind by symmetry.

We then identify what actually limits such a calibration, and it is not model
capacity. Fitted on the same twelve $J/\psi$ anchors, a five-parameter
Rochester-form family passes $71\%$ of held-out slices while a $20{,}559$-parameter
conditional density network passes $45\%$. What limits it is the information in the
chosen kinematic cells: the best four anchor cells come within a factor $1.6$ of
the twenty-cell answer, while the median four are two orders of magnitude worse,
and the floor that remains is set by the precision of the worst anchor rather than
by the number of cells.

Finally we calibrate the test itself. Applying one fixed response to two truth
ensembles moves the recovered width by a median $2.8\%$ and by up to $64\%$ in the
worst cell, so a closure of this form is a $\sim$10\% instrument; the headline count
carries $\pm8$ slices from reference fluctuations, $\pm2$ from the truth route and
$\pm1$ from the training seed. The simulator closes 22 of 36 slices within $10\%$
(28 at $2\sigma$). We state the boundary rather than a single accuracy number:
azimuthal resolution, tails and the event-level common mode are not recoverable
from reconstructed pairs by any observable we construct, and recovering them needs
information from below the pair.
\end{abstract}"""

# ---------------------------------------------------------------- significance
i2 = s.index("\\section*{Significance}")
i3 = s.index("\\section{Introduction}")
SIGNIFICANCE = r"""\section*{Significance}
A detector response is normally learned from simulated pairs, so every downstream
result inherits a dependence on the simulation. This work shows which part of that
response is already fixed by physics known exactly --- the resonance masses --- and
which part is not, and it does so as a measurement rather than as an assumption. The
practical consequence is an unpaired-trained fast simulator whose accuracy is
reported as a boundary: 22 of 36 development slices close within $10\%$, 28 at
$2\sigma$, and the held-out $\Upsilon(1S)$ median ratio is $1.005$. The more
transferable result is the scaling of that accuracy with the measurement design: for
a four-parameter response, which kinematic cells are sampled matters more than how
many are sampled, and the floor is the precision of the worst anchor rather than the
capacity of the model.

"""

# ---------------------------------------------------------------- introduction
INTRODUCTION = r"""\section{Introduction}

Detector simulation sets the cost and the systematics of most LHC analyses. A fast
simulator replaces part of it, but training one conventionally requires paired
truth--reconstruction samples from the very simulation being replaced, which moves
the dependence rather than removing it. Unpaired approaches exist --- transport
models trained directly between a theoretical and an experimental space, of which
OTUS \citep{otus2021} trains on unlabelled data --- but they do not supply a
pair-level response kernel, and we make no claim about their paired-data needs.
Other generative replacements of detector simulation \citep{paganini2018,badger2021}
likewise take simulated showers as their training target.

For the narrower problem of a pair-level momentum response there is already a mature
approach: the Rochester muon calibration extracts momentum scale and resolution from
the $Z$ and $J/\psi$ line shapes under a smooth parameterisation. It answers the
question ``what are the parameters'', however, and not ``how much of the response do
these peaks determine''. That second question is the one that decides whether an
unpaired calibration can be trusted, and it has a discouraging theoretical
background: blind deconvolution is non-identifiable for a symmetric kernel against a
symmetric truth \citep{delaigle2016}, and additive-noise identifiability theorems
assume homoscedasticity \citep{anm}, which a detector violates by construction.

This paper therefore treats the calibration as an \emph{information} problem. We ask
what a set of known resonance masses determines about the dimuon response, and our
central finding is that the binding constraint is the information carried by the
chosen kinematic cells rather than the capacity of whatever model is fitted to them.
Three consequences follow, and they organise the paper.

\begin{enumerate}
\item \textbf{What is constrained.} A four-parameter response has no null direction
under 20 conditional mass spectra, but its worst direction is azimuthal smearing and
is determined two orders of magnitude worse than its best
(\S\ref{sec:boundary}). The mass peak does not separate momentum from angular
resolution; what is identified is a projection.

\item \textbf{How much information is needed.} The uncertainty along that worst
direction is governed by which cells are measured, not by how many: the best four
anchors reach within a factor $1.6$ of the twenty-cell answer while the median four
are two orders worse, and the floor is the per-anchor precision
(\S\ref{sec:scaling}). Consistent with this, a five-parameter analytic family
outperforms a $20{,}559$-parameter network given the same anchors
(\S\ref{sec:benchmark}).

\item \textbf{What limits the test.} A closure of this form is a $\sim$10\%
instrument. One fixed response applied to two truth ensembles moves the recovered
width by a median $2.8\%$ and by up to $64\%$ in the worst cell
(\S\ref{sec:instrument}), and the two truth routes give opposite $|\eta|$ slopes at
$4.1\sigma$ (\S\ref{sec:twotruth}). The headline count therefore carries
$\pm8$ slices from reference fluctuations, $\pm2$ from the truth route and $\pm1$
from the seed.
\end{enumerate}

What this buys is a calibration whose accuracy is stated as a domain rather than as a
number. The resulting simulator closes 22 of 36 slices within $10\%$ and 28 at
$2\sigma$, and the paper ends by delimiting where that domain stops: no observable
formed from the reconstructed pair recovers the azimuthal resolution
(\S\ref{sec:extra}), the tail is not calibratable from a line shape
(\S\ref{sec:tail}), and the $Z$ contributes no usable anchor because its
``Gaussian'' width is not separable from its line shape (\S\ref{sec:zdecomp}).

"""

s = s[:i0] + ABSTRACT + "\n\n" + SIGNIFICANCE + INTRODUCTION + s[i3 + len("\\section{Introduction}"):]
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("abstract, significance and introduction replaced")
