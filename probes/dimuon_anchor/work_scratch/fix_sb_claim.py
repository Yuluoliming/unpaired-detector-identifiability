import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
log=[]
def rep(old,new,tag):
    global s
    if old not in s: log.append(("MISS",tag)); return
    s = s.replace(old,new,1); log.append(("OK",tag))

# 1) the withdrawn S/B claim in the body
rep(r"""The $Z$ is shown in the fourth panel without a ratio strip, and the
reason is measured rather than argued: its signal-to-background ratio is
$0.03$ inside $\pm1\sigma$ and $0.13$ at $\pm6\sigma$, so a
``simulator $+$ fitted background'' curve for the $Z$ measures the fit, not the
simulator. A parameter-free sideband subtraction was tried as well and is also
unusable at that $S/B$. The same degeneracy is why the $Z$ is excluded from the
anchor table.""",
r"""The $Z$ is shown in the fourth panel without a ratio strip. The reason
first given for that --- that its signal-to-background ratio is $0.03$ --- was
wrong and is withdrawn. That number came from a quadratic background fitted over
the window, and over $40$~GeV a quadratic can mimic a $4.5$~GeV-wide
Breit--Wigner: the fit was describing the $Z$ peak itself as background. With a
generated Drell--Yan continuum ($p p \to \mu^+\mu^-$ with the $Z$ excluded,
$\sigma = 68.3$~pb, stored as a separate labelled component) the window is
signal dominated instead: the fitted signal fraction is $66$--$78\%$ across five
window choices and five template smearings
(\texttt{continuum\_decomposition\_verdict.json}). Those fractions are not
yet quotable --- the two-template fit has $\chi^2/\mathrm{ndf}$ in the hundreds,
so the continuum template is inadequate --- but the qualitative conclusion
reverses: the $Z$ window is not background dominated. What still excludes the
$Z$ from the anchor table is the width criterion below, not the background.""",
    "withdraw S/B=0.03 in body")

# 2) the figure caption
rep(r"""The $Z$ panel carries no ratio strip because its
$S/B$ is $0.03$; the comparison there is still shown, but it is dominated by the
fitted background and is not a test of the response.""",
r"""The $Z$ panel carries no ratio strip because the
continuum template available for it is not yet good enough to support one
($\chi^2/\mathrm{ndf}$ in the hundreds); the comparison is still shown so the
reader can see it, but it is not a test of the response.""",
    "caption")

# 3) the spectral-closure caveat about the quadratic absorbing the peak
rep(r"""the quadratic background absorbs $2.66\times10^{6}$ of the $3.02\times10^{6}$
events in the window, so the total shape is set by the Breit--Wigner times the
QED final-state radiation --- both supplied by the prior, not by the response.""",
r"""a quadratic background absorbs $2.66\times10^{6}$ of the $3.02\times10^{6}$
events in the window --- which, as shown in the previous subsection, is the
quadratic describing the $Z$ peak rather than a measurement of background --- so
the total shape is set by the Breit--Wigner times the QED final-state radiation,
both supplied by the prior, not by the response.""",
    "spectral-closure caveat")

p.write_text(s, encoding="utf-8", newline="\n")
for st,tag in log: print(f"  {st:5s} {tag}")
