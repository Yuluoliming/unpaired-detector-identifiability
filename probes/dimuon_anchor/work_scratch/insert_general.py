import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
i = next(k for k,l in enumerate(lines) if l.strip() == r"\section{Discussion}")
block = r"""\subsection{Where this generalises, and where it stops}
\label{sec:general}

Three conditions make self-calibration work, and they are all measurable before the
analysis is designed.

\emph{Narrow resonances with rate.} A peak anchors the response only if its
intrinsic width is far below the resolution it is meant to measure. Here
$\Gamma/\sigma$ is $6\times10^{-4}$ for the $J/\psi$ and $3$ for the $Z$; the first
is an anchor, the second is not, and the criterion is quantitative rather than a
matter of taste.

\emph{Cells that span the response's variation.} The scaling of
\S\ref{sec:scaling} is the transferable result: at the minimum of four cells the
best subset is within a factor $1.6$ of the twenty-cell answer while the median
subset is two orders worse. What matters is covering the directions the response
varies in --- one in $|\eta|$, one in $p_T$ --- not accumulating measurements. A
calibration that samples one direction and not the other cannot work, which is
exactly what the $71\%\to10\%$ collapse above reports: removing the $|\eta$
dependence costs more than every other simplification combined.

\emph{A width estimator whose precision is not the bottleneck.} The floor in
Fig.~\ref{fig:scaling} is the per-anchor precision, not the cell count. Improving
the model past that floor is not possible; improving the anchors is, and for
$\Upsilon(1S)$ that is already beyond this data set.

What does not transfer is the channel itself. For electrons the radiative tail
dominates the line shape far more than for muons, so the same peak carries less
information about the detector and more about QED. For jets there is no narrow
resonance at all, and the whole programme fails at the first condition. The
boundary of the method is therefore not the model, the loss or the optimiser: it is
whether a narrow, frequent resonance exists whose decay products sample the
response in more than one direction.

""" + i*""
lines[i:i] = block.split("\n")
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("generalisation subsection inserted into the Discussion")
