import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
old_anchor = r"""The $\Upsilon(1S)$ region never enters"""
new = r"""We also tested the Z as a scale anchor, which is what the original design
intended: its fitted peak position constrains the momentum scale even though its
width does not constrain the resolution. Wired in as three position-only bins and
trained with otherwise identical hyperparameters, the closure degrades from
29/36 to 27/36 and every median ratio moves up by about 4\% (1.023$\to$1.062,
1.009$\to$1.040, 1.004$\to$1.032; \texttt{z\_scale\_anchor\_test.json}). The Z
position bins themselves are fitted well, to 2--8~MeV; the damage is to the
shared low-mass scale, because the Z peak sits $0.42\%$ below the PDG mass
through QED final-state radiation, and using the observed peak as a scale
reference biases that scale. The Z can only be used after an explicit FSR
correction, which this work does not have. The delivered model is therefore
$J/\psi$-only, and we state that rather than the $J/\psi+Z$ of the original plan.
The $\Upsilon(1S)$ region never enters"""
assert old_anchor in s
s = s.replace(old_anchor, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("paper text updated")
