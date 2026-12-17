import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
anchor = "\\section{Discussion}\n"
assert anchor in s
new = r"""\subsection{Held-out events, and why the pass count is not a stable statistic}
\label{sec:heldout}

The closure above reuses the events it was compared against. To test on events that
took no part in either the fit or the reference measurement, the pair-level data
were split by \texttt{event\_id} into two disjoint halves (an event never
contributes pairs to both halves), the anchors were remeasured on each half
separately, the response was fitted on the even half only, and the closure was
evaluated on the odd half. That model closes $30/36$.

The number is \emph{higher} than the $22/36$ obtained on the full sample, which
cannot be a statement about model quality. The reason is measurable: splitting the
same data by event moves the reference mass widths themselves, by a median of
$2.0\%$ and by up to $27\%$ in the sparsest $\Upsilon(2S)$ cells
(\texttt{split\_difference.json}). Against a fixed $\pm10\%$ acceptance band, a
pass count computed on any half-sample therefore inherits an ambiguity.

Quantified on the full-sample closure: \textbf{8 of the 36 slices lie within one
reference fluctuation ($2.0\%$) of the $10\%$ boundary}
(\texttt{band\_stability.json}). The pass count carries an ambiguity of
$\pm8$ slices. It is an acceptance statistic, not a measurement, and this paper
should not treat $22/36$ or $30/36$ as a result with a precision.

What can be quoted with meaning is the per-slice ratio and its uncertainty, and
the systematic pattern in $|\eta|$: the model is systematically narrow for
$|\eta|<1.2$ and systematically wide for $|\eta|>1.8$. That pattern is stable
across the split, unlike the count.

""" + anchor
s = s.replace(anchor, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("held-out + band-stability subsection inserted before Discussion")
