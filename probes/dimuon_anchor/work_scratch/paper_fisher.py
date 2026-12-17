import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
log=[]
def rep(o,n,t):
    global s
    if o not in s: log.append(("MISS",t)); return
    s = s.replace(o,n,1); log.append(("OK",t))

# ---- the identifiability subsection: replace the inclusive-width test with the Fisher result
rep(r"""Everything above is a statement about the dimuon \emph{mass}. We therefore asked
how much a mass peak can actually say about the single-muon response. Two
responses were built on the same observed kinematics: $R_A$ with a 1.0\% per-muon
$p_T$ smearing and no angular error, and $R_B$ with \emph{half} the $p_T$ smearing
(0.50\%) plus an azimuthal error on each muon, scanned until the resulting mass
width matched. At 1.50~mrad the two are indistinguishable in mass: $R_A$ gives
36.3~MeV and $R_B$ 36.6~MeV, a difference of \textbf{0.87\%}, while the per-muon
momentum errors differ by a factor of \textbf{2.0}
(Fig.~\ref{fig:boundary}, \texttt{identifiability\_test.json}).

The mass peak therefore identifies an \emph{effective} response in the mass
direction, not the individual momentum and angular resolutions. This is not a
limitation of our particular model: any method that calibrates on resonance
masses alone --- including a Rochester-style parameterisation --- faces the same
degeneracy, which is why the comparison between them has to be made on a
statistic other than the mass lineshape. We regard the factor-2 degeneracy at
sub-percent lineshape agreement as the central quantitative result of this work,
and it is what a next-stage blind test must break.""",
r"""Everything above is a statement about the dimuon \emph{mass}. How much do the
mass spectra actually constrain? This is answered with a known truth rather than
by adding noise to already-smeared data: a four-parameter response
$(a_0, b, \sigma_\eta, \sigma_\phi)$, with
$\sigma(p_T)/p_T=\sqrt{a_0^2+(b\,p_T)^2}$, is generated at
$(0.90\%, 3.3\times10^{-4}, 3.0\times10^{-4}, 1.0\times10^{-4})$, its mass width
is predicted separately in each of the 20 anchor cells, and the Jacobian of those
20 conditional widths with respect to the four parameters is computed. The Fisher
matrix follows from that Jacobian and a per-cell uncertainty.

The result is quantitative and \emph{weaker} than an earlier version of this work
claimed. The Jacobian has condition number $113$: the conditional spectra
constrain all four parameters, with no null direction. The information spectrum
spans a factor 96 between its best and worst constrained combinations; the
weakest direction is determined to $\sigma\simeq2.0\times10^{-4}$, which is of the
same order as the angular smearing itself ($1.0\times10^{-4}$) and about half the
curvature term ($3.3\times10^{-4}$). The correct statement is therefore a
\emph{poorly constrained direction of known size}, not an unidentifiable one
(\texttt{fisher\_rank\_verdict.json}). An earlier draft reported instead that a
factor-2 change in the per-muon momentum error leaves a single \emph{inclusive}
central width unchanged to $0.87\%$; that comparison used one number where the
data offer twenty, and is superseded.

What this fixes is also what the next stage must do. A per-muon residual
comparison, rather than a mass peak, is the observable that sharpens the weakest
direction; it is not available in an open-data sample without isolation, and it
is the reason the boundary is where it is.""",
    "identifiability subsection")

# ---- the figure caption
rep(r"""\caption{Dimuon mass core width against an azimuthal smearing applied to each
muon, at a fixed per-muon $p_T$ error of 0.50\%. The dashed line is a response
with a $p_T$ error of 1.00\% and no angular error. The two responses agree in
mass to 0.87\% although their per-muon momentum resolutions differ by a factor
of two: the mass peak measures this curve, not the $p_T$ error.}""",
r"""\caption{The single-inclusive-width comparison that an earlier draft used to
argue a factor-2 degeneracy: mass core width against an azimuthal smearing at a
fixed per-muon $p_T$ error of 0.50\%, with the dashed line a response at a
$1.00\%$ $p_T$ error and no angular error. The two agree to $0.87\%$ in this one
number. The multi-cell Fisher analysis in the text supersedes this: with all 20
conditional widths the four parameters are constrained, and the degeneracy
appears as a direction of large but finite uncertainty rather than a null space.}""",
    "figure caption")

# ---- abstract, first claim
rep(r"""mass width to 0.87\%, so what is identified here is an effective response in the""",
r"""mass width, so what is identified here is a projection of the response; a
four-parameter analysis on 20 conditional spectra shows the projection has no null
direction but one combination is constrained about 96 times worse than the best.
What that fixes is not the individual resolutions. An earlier version reported a
$0.87\%$ width agreement for a factor-2 momentum change as an identifiability
boundary; that used one inclusive width and is superseded, and the identified
quantity is a""",
    "abstract claim")

# ---- abstract, second claim
rep(r"""identifiability boundary is measured --- a factor-2 change in the per-muon
momentum resolution leaves the mass width unchanged to 0.87\%. The tails and""",
r"""identifiability boundary is measured quantitatively rather than asserted: on 20
conditional mass spectra the response Jacobian has condition number 113 and its
weakest direction, of known size, is where the boundary lies. The tails and""",
    "abstract claim 2")

# ---- discussion
rep(r"""The identifiable content of this data set is the momentum scale and the core
resolution; the tails, the inter-component correlations and the event-level
common mode are not.""",
r"""The identifiable content of this data set is a projection of the response: a
combination of momentum scale, momentum resolution and the two angular widths
that the conditional mass spectra constrain, with one direction some 96 times
less well determined than the best. The individual resolutions, the tails, the
inter-component correlations and the event-level common mode are not separately
identified.""",
    "discussion")

p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
for st,t in log: print(f"  {st:5s} {t}")
