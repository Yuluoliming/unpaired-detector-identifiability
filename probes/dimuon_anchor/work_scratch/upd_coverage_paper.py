import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
anchor = r"\subsection{What the mass peak can and cannot identify}"
new = r"""\subsection{The response is anchored in $p_T$, not in mass}
\label{sec:coverage}

The response network takes $(\log p_T,\eta,q)$ as input; \emph{the dimuon mass
never enters it}. ``Mass coverage'' is therefore not the relevant axis --- what
matters is the muon-$p_T$ range that the anchors populate. Measured
(\texttt{kinematic\_coverage.json}), the three narrow resonances occupy a single
kinematic regime: the median muon $p_T$ is $12.7$~GeV for the $J/\psi$, $10.8$~GeV
for the $\psi(2S)$ and $9.4$~GeV for the $\Upsilon(1S)$. Training on three masses
therefore does not give three independent kinematic anchors; it samples one region
at three masses.

The Z is the exception and the only one: its muons have a median $p_T$ of
$39.9$~GeV and $49.6\%$ of them exceed $40$~GeV, against $1.3\%$ for the
$J/\psi$. Every anchor cell above $40$~GeV is populated by the Z alone, and that
cell is not in the loss. The consequence is specific: the $\Upsilon(1S)$ mass
extrapolation is safe, because its muons lie inside the $J/\psi$-anchored range,
while anything at high muon $p_T$ --- the Z itself, boosted $J/\psi$, any
high-energy application --- is a $p_T$ extrapolation with no anchor data at all.
The sentence ``the response is universal between 3 and 91~GeV'' is not supported
by this data set. What is supported is a validated response for muon
$p_T\simeq3.5$--$40$~GeV calibrated on three narrow resonances.

This also explains why adding the Z to the loss degraded the closure: with one
shared trunk conditioned on $(\log p_T,\eta,q)$, a constraint at $40$--$200$~GeV
cannot be satisfied without moving the response at $5$--$20$~GeV. Exploiting the
Z requires $p_T$-dependent flexibility or a separate high-$p_T$ normalisation,
which this work does not have.

""" + anchor
assert anchor in s
s = s.replace(anchor, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("coverage section added")
