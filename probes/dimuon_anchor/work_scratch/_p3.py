
p="C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex"
s=open(p,encoding="utf-8").read()
reps=[]
reps.append(("""Between 3.10 and 9.46~GeV the values agree to 13\\%
($1.010\\%$, $0.966\\%$, $0.893\\%$). They should be read with care: the three
resonances do not share the same kinematic distribution, so a common $\\sigma_m/\\mu$
at different mean $p_T$ is a statement about the combination
$\\sigma_{\\rm rel}(p_T)$ sampled at those $p_T$, not a proof of mass independence in
isolation. What supports the mass-independence reading is that the response is
conditioned on $(p_T,\\eta)$ rather than on $m$ (\\S\\ref{sec:model}), so any residual
mass dependence would have to enter through kinematics alone. The $Z$ is
\\emph{excluded}, and this is a result of""",
"""Between 3.10 and 9.46~GeV the three values are $1.010\\%$, $0.966\\%$ and $0.893\\%$,
a $13\\%$ spread. That is not mass independence. Including the $Z$ with the same
inclusive fit, $\\sigma_m/\\mu$ spans a factor $1.82$ across 3.1--91.2~GeV
($0.0101$, $0.0097$, $0.0089$ and $0.0163$ for the $J/\\psi$, $\\psi(2S)$,
$\\Upsilon(1S)$ and $Z$), and the spread survives a per-$|\\eta|$ fit: the fixed-width
Gaussian widths run from $1123$ to $2282$~MeV (factor $2.03$) and the free-width ones
from $598$ to $1481$~MeV (factor $2.48$) (\\texttt{z\\_anchor\\_corrected.json}). The
mass-independence statement is therefore \\emph{withdrawn} for the inclusive comparison;
re-deriving it per $|\\eta|$ with matched acceptance is not done here. What remains is
the weaker statement that the response is conditioned on $(p_T,\\eta)$ rather than on
$m$ (\\S\\ref{sec:model}), so any residual mass dependence must enter through
kinematics. The $Z$ is
\\emph{excluded}, and this is a result of"""))
reps.append(("""resonances are mutually consistent over 3.10--9.46~GeV (13\\% spread). The $Z$ is
shown for both Lorentzian treatments; the variants bracket a factor 1.8, which
is why it is not used as an anchor.}""",
"""resonances span 3.10--9.46~GeV (13\\% spread). Including the $Z$ with the same
inclusive fit, $\\sigma_m/\\mu$ spans a factor 1.82 across 3.1--91.2~GeV; the two
Lorentzian treatments bracket the $Z$ value, which is why it is not used as an
anchor.}"""))
reps.append(("The held-out $\\Upsilon(1S)$ median\nratio is $1.005$ (5 of 10 slices inside 10\\%).}",
             "The held-out $\\Upsilon(1S)$ median\nratio is $0.979$ (6 of 10 slices inside 10\\%).}"))
reps.append(("""are 1.043, 1.011 and 1.005, with Kolmogorov--Smirnov distances 0.015, 0.008 and
0.007.""",
"""are 1.087, 1.018 and 1.003, with $\\chi^2/\\mathrm{ndf}$ of 33.9, 5.9 and 4.8 over
50 bins; the $J/\\psi$ value is dominated by the tail mismatch quantified in
\\S\\ref{sec:tail}."""))
for old,new in reps:
    assert s.count(old)==1, ("COUNT", s.count(old), old[:70])
    s=s.replace(old,new)
open(p,"w",encoding="utf-8").write(s)
print("ok",len(reps))
