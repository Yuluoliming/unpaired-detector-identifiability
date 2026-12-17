import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
anchor = r"\section{Discussion}"
add = r"""\subsection{The same closure with a generator-truth prior}
\label{sec:indep}

The delivered model is trained with truth kinematics rebuilt from the observed
pairs, which folds the acceptance in and makes the response the only unknown ---
but it also means the truth is not independent of the data. As a cross-check the
model was retrained with the truth taken directly from the generator prior,
reweighted in pair $p_T$ to the data. That arm closes $28/36$ slices, against
$29/36$ for the delivered arm (\texttt{v8c\_prior\_rw/hist\_validation.json}).

The counts agree; the \emph{failure patterns} do not. The generator-truth arm
fails systematically at large $|\eta|$, where it produces widths $0.68$--$0.82$
times the measured ones, whereas the delivered arm's failures are spread across
kinematics. A bias that grows with $|\eta|$ and is absent when the truth comes
from the data points at the $|\eta|$ dependence of the response rather than at
its overall level, and it is the response's $\eta$ slope that this data set
constrains least well: the anchor precision degrades from $0.29\%$ in the barrel
to several percent at $|\eta|>1.8$.

""" + anchor
assert anchor in s
s = s.replace(anchor, add, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("independent-truth subsection added")
