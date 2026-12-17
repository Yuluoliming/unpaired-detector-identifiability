import json, pathlib
bud = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/systematics/budget.json", encoding="utf-8"))

def esc(t):
    return t.replace("%", "\\%").replace("_", "\\_")

lines = []
for r in bud["rows"]:
    st = "\\textbf{not measured}" if "not measured" in r["kind"] else "measured"
    lines.append(esc(r["source"]) + " & " + esc(r["size"]) + " & " + st + " \\\\")
tex_rows = "\n".join(lines)

sig = r"""
\section*{Significance}
A detector response is normally learned from simulated pairs, which makes every
downstream result depend on the simulation. We show which part of that response
is already fixed by physics that is known exactly --- the resonance masses ---
and which part is not. The practical consequence is a working, unpaired-trained
fast simulator for dimuon resonances whose accuracy is stated as a boundary
rather than as a single number: 28 of 36 kinematic slices close within 10\%, the
held-out $\Upsilon(1S)$ resolution is predicted to 1.6\%, and the tails, the
event-level common mode and the trigger efficiency are explicitly excluded
because the anchors cannot constrain them.
"""

table = r"""
\begin{table}[t]
\centering
\scriptsize
\begin{tabular}{p{0.40\textwidth}p{0.36\textwidth}p{0.14\textwidth}}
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
if "section*{Significance}" not in s:
    s = s.replace(r"\section{Introduction}", sig + "\n" + r"\section{Introduction}", 1)
if "label{tab:budget}" not in s:
    s = s.replace(r"\section{Discussion}", table + "\n" + r"\section{Discussion}", 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("added:", "Significance" in s, "tab:budget" in s)
