import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
anchor = r"\subsection{The response is anchored in $p_T$, not in mass}"
new = r"""\subsection{Where resonance anchoring stops, and why}
\label{sec:criterion}

The coverage limit above is not a limitation of the method; it follows from a
property of the resonances themselves. A resonance can anchor the resolution at a
given kinematics only if (i) its muons populate that cell \emph{and} (ii) its
natural width is far below the resolution it is asked to measure. Otherwise the
observed width is dominated by the intrinsic line shape and the deconvolution is
degenerate, however large the sample.

Table~\ref{tab:criterion} evaluates the criterion on the four narrow states and
the Z. The quarkonia have $\Gamma/\sigma = 6\times10^{-4}$ to
$8\times10^{-3}$: their observed width \emph{is} the detector resolution. The Z
has $\Gamma/\sigma = 3.09$, i.e.\ its intrinsic width is three times the
resolution it would be measuring. No amount of statistics repairs that; it is why
the Z cannot be a resolution anchor and why the line-shape model choice for the Z
carries the factor 1.8 systematic reported above.

The consequence is a boundary that belongs to the data rather than to the analysis:
between $\Upsilon(2S)$ at 10.02~GeV and the $Z$ at 91.19~GeV this spectrum
contains no narrow dimuon resonance, and the one resonance above that gap fails the
width criterion by a factor of three. The response is therefore constrained where
the muon $p_T$ is $3.5$--$40$~GeV and unconstrained above it, and no additional
resonance in this data set can change that.

\begin{table}[t]
\centering
\begin{tabular}{lccc}
\toprule
resonance & $\Gamma$ [MeV] & $\sigma$ [MeV] & $\Gamma/\sigma$ \\
\midrule
$J/\psi$   & $0.093$ & $31.2$ & $0.003$ \\
$\psi(2S)$ & $0.294$ & $35.6$ & $0.008$ \\
$\Upsilon(1S)$ & $0.054$ & $84.3$ & $0.001$ \\
$\Upsilon(2S)$ & $0.032$ & $49.3$ & $0.001$ \\
$Z$        & $2495$   & $807$  & $\mathbf{3.09}$ \\
\bottomrule
\end{tabular}
\caption{Natural width against the measured resolution. A resonance is usable as a
resolution anchor only when this ratio is far below one. The Z fails it by a
factor of three, independently of its statistics.}
\label{tab:criterion}
\end{table}

""" + anchor
assert anchor in s
s = s.replace(anchor, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("criterion section + table added")
