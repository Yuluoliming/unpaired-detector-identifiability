import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
i = next(k for k,l in enumerate(lines) if l.startswith(r"\subsection{Comparison with an analytic Rochester-type family}"))
block = r"""\subsection{Benchmark against simpler and stronger baselines}
\label{sec:benchmark}

The comparison that matters is not between the network and one analytic family,
but between the network and everything simpler it could be replaced with, on the
same anchors, the same held-out cells and the same width estimator. Table
\ref{tab:benchmark} does that. Every analytic row is a point in the parameter space
of the same family, so the code path is identical; the network row is the
delivered checkpoint.

\begin{table}[t]
\centering
\small
\input{tables/benchmark}
\caption{The fast simulator against five baselines, all fitted on the 12 usable
$J/\psi$ anchors and evaluated on the same held-out cells. ``Anchor lookup'' is
not a fit: each held-out cell borrows the nearest $J/\psi$ anchor. It passes every
in-sample cell and almost no held-out one --- the clearest statement of why a model
is needed at all. The five-parameter family wins on every column.}
\label{tab:benchmark}
\end{table}

Three things in the table are worth stating explicitly, because they are what the
numbers mean rather than what they say.

First, the anchor lookup memorises perfectly and extrapolates not at all: $19/19$
in-sample, $2/21$ out-of-sample. It is the row that justifies having a model, and
it also shows what an in-sample number is worth.

Second, the $\eta$ dependence carries the whole result. Removing it ---
$a\oplus b\,p_T$ with no $\eta$ term --- costs $61$ percentage points of held-out
pass fraction ($71\%\to10\%$), more than every other simplification combined. The
response is not describable by a constant or a $p_T$-only law.

Third, the five-parameter family beats the $20{,}559$-parameter network on every
metric in the table: $71\%$ against $45\%$ held out, median $|\log|$ $0.054$
against $0.108$, and mean $\log^2$ $0.0179$ against $0.0214$. This is the same
conclusion as the pairwise comparison above, now with the simpler baselines on the
page so that the ordering is visible rather than asserted.

"""
lines[i:i] = block.split("\n")
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("benchmark subsection inserted before the Rochester comparison")
