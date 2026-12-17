# historical one-shot insertion script; numbers kept in sync with paper/main.tex as of 2026-10-28
﻿import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
i = next(k for k,l in enumerate(lines) if l.startswith(r"\subsection{Benchmark against simpler and stronger baselines}"))
block = r"""\subsection{How many anchor cells are needed}
\label{sec:scaling}

The Fisher analysis above uses all 20 anchor cells. The design question is how
that degrades as cells are removed, and it has a sharp and transferable answer
(Fig.~\ref{fig:scaling}). Subsets of $m$ cells are drawn at random from the 20,
and for each the uncertainty along the worst-constrained direction,
$1/\sqrt{\lambda_{\min}(F_S)}$, is computed.

Three things follow. At $m=4$ --- exactly the number of parameters --- the
geometry of the chosen cells decides everything: the best 4-cell subset reaches
$2.58\times10^{-4}$, within a factor $1.23$ of the 20-cell result, while the median
4-cell subset reaches $1.29\times10^{-2}$ and the worst leaves a direction
essentially unconstrained. \emph{Which} cells are used matters more than how many.
Second, the median subset needs about 12 cells to come within a factor $1.6$ of
the floor. Third, there is a floor at $2.1\times10^{-4}$ set by the measured anchor
precision, not by the number of cells: adding cells past $\sim$12 buys almost
nothing, because the limiting quantity is how well each anchor width is measured.

That is the transferable statement of this work. Any calibration built on
resonance anchors needs cells that span the response's variation --- here one
$|\eta|$ and one $p_T$ dimension --- not merely a large number of measurements.

\begin{figure}[t]
\centering
\includegraphics[width=0.68\textwidth]{anchor_scaling.png}
\caption{Information along the worst-constrained response direction against the
number of anchor cells used. The band spans random subsets; the solid line is the
median. The dotted line is the floor implied by the $1\%$ per-cell anchor
precision. At the minimum of four cells the choice of cells dominates: the best
four are already within a factor $1.23$ of the twenty-cell result while the median
four are two orders worse.}
\label{fig:scaling}
\end{figure}

""" + i*"" 
assert block and True
lines[i:i] = block.split("\n")
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("scaling subsection inserted")
