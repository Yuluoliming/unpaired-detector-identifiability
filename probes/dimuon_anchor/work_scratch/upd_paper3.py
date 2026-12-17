import json, pathlib
bud = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/systematics/budget.json", encoding="utf-8"))
rows = "\n".join(
    rf"{r['source'].replace('_',' ')} & {r['size'].replace('%','\%').replace('_',' ')} & {r['kind']} \\"
    for r in bud["rows"])
tex_rows = rows.replace("& measured &", "& measured &").replace("& not measured / blocked &", "& \\textbf{not measured} &").replace("& not measured &", "& \\textbf{not measured} &").replace("& measured (model systematics) &", "& measured &")

sig = r"""
\section*{Significance}
A detector response is normally learned from simulated pairs, which makes every
downstream result depend on the simulation. We show which part of that response
is already fixed by physics we know exactly --- the resonance masses --- and which
part is not. The practical consequence is a working, unpaird-trained fast
simulator for dimuon resonances whose accuracy is stated as a boundary rather
than as a single number: 28 of 36 kinematic slices close within 10\%, the
held-out $\Upsilon(1S)$ resolution is predicted to 1.6\%, and the tails, the
event-level common mode and the trigger efficiency are explicitly excluded
because the anchors cannot constrain them.
"""

table = r"""
\begin{table}[t]
\centering
\scriptsize
\begin{tabular}{p{0.42\textwidth}p{0.34\textwidth}p{0.16\textwidth}}
\toprule
source & size & status \\
\midrule
""" + tex_rows + r"""
\bottomrule
\end{tabular}
\caption{Systematic budget assembled from the stored artefacts. Entries marked
\emph{not measured} are excluded from every quoted result; they are listed here
rather than omitted.}
\label{tab:budget}
\end{table}
"""

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
anchor = r"\section{Introduction}"
assert anchor in s
s = s.replace(anchor, sig + "\n" + anchor, 1)
anchor2 = r"\section{Discussion}"
assert anchor2 in s
s = s.replace(anchor2, table + "\n" + anchor2, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("added significance statement and budget table")
