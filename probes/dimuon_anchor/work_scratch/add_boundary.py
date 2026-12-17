import pathlib, json
d = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/identifiability_test.json").read_text(encoding="utf-8"))
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
log = []
def rep(old, new, tag):
    global s
    if old not in s: log.append(("MISS", tag)); return
    s = s.replace(old, new, 1); log.append(("OK", tag))

anchor = r"\subsection{What is not identifiable}"
new = r"""\subsection{What the mass peak can and cannot identify}
\label{sec:boundary}

Everything above is a statement about the dimuon \emph{mass}. We therefore asked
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
and it is what a next-stage blind test must break.

\begin{figure}[t]
\centering
\includegraphics[width=0.72\textwidth]{identifiability_boundary.png}
\caption{Dimuon mass core width against an azimuthal smearing applied to each
muon, at a fixed per-muon $p_T$ error of 0.50\%. The dashed line is a response
with a $p_T$ error of 1.00\% and no angular error. The two responses agree in
mass to 0.87\% although their per-muon momentum resolutions differ by a factor
of two: the mass peak measures this curve, not the $p_T$ error.}
\label{fig:boundary}
\end{figure}

""" + anchor
rep(anchor, new, "boundary subsection + figure")

# scope inventory table, placed at the start of Results
scope = r"""\begin{table}[t]
\centering
\small
\begin{tabular}{p{0.30\textwidth}p{0.34\textwidth}p{0.26\textwidth}}
\toprule
item & content & source \\
\midrule
anchor bins in the loss & 12 $J/\psi$ cells & data \\
anchor bins computed, not used & 5 $Z$ $|\eta|$ slices (one $p_T$ cell) & data \\
truth kinematics & observed $(p_T,y,\phi)$ rebuilt at the PDG mass & data (acceptance folded in) \\
truth shape for cross-checks & MG5+Pythia and Pythia \texttt{Onia:all(3S1)}, 680{,}610 pairs & generator \\
background & Gaussian + quadratic, fitted per window & data \\
trigger efficiency & none usable (5/17/185 survivors) & --- \\
peak-position reference & fitted data peak, not the PDG mass & data \\
development set & 16 $J/\psi$ (12 in-sample), 10 $\psi(2S)$, 10 $\Upsilon(1S)$ & data \\
\textbf{frozen test set} & \textbf{not yet defined} & --- \\
\bottomrule
\end{tabular}
\caption{What this study actually uses and where each ingredient comes from. The
frozen test set does not exist yet; until it does, every closure number here is
development-set performance.}
\label{tab:scope}
\end{table}

"""
rep(r"\section{Results}", r"\section{Results}" + "\n\n" + scope, "scope inventory table")

p.write_text(s, encoding="utf-8", newline="\n")
for st, tag in log: print(f"  {st:5s} {tag}")
