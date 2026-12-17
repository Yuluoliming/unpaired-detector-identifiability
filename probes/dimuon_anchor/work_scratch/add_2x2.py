import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = r"""That pattern is not what it first looks like."""
new = r"""The design is completed by crossing the truth routes with the event split, so that
all four combinations are measured on the same cells
(\texttt{two\_by\_two.json}):

\begin{center}
\begin{tabular}{lcc}
\toprule
 & all events & train half $\to$ test half \\
\midrule
data-derived truth  & $22/36$ & $30/36$ \\
prior-derived truth & $22/36$ & $24/36$ \\
\bottomrule
\end{tabular}
\end{center}

The held-out arms pass more slices in both cases. That is not better
generalisation and it is not an anchor offset either: the two halves' anchor widths
differ by a median of $0.17\%$, far too little to move several slices. It is the
same reference-and-ensemble ambiguity already quantified --- the shift is eight and
four slices respectively, inside the $\pm8$ band of \S\ref{sec:heldout} --- and the
paper makes no claim from it beyond the fact that the count is not stable under the
event partition either.

That pattern is not what it first looks like."""
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("2x2 table added to the truth-routes section")
