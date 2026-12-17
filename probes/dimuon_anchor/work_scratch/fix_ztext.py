import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
log = []
def rep(old, new, tag):
    global s
    if old not in s: log.append(("MISS", tag)); return
    s = s.replace(old, new, 1); log.append(("OK", tag))

rep(r""" The $Z$ is absent from the mass-response panel on
purpose: its quadratic background absorbs $2.66\times10^{6}$ of the
$3.02\times10^{6}$ events in the window, so for the $Z$ a
``simulator + fitted background'' curve measures the fit, not the simulator. The
same degeneracy is why the $Z$ is excluded from the anchor table.""",
r""" The $Z$ is shown in the fourth panel without a ratio strip, and the
reason is measured rather than argued: its signal-to-background ratio is
$0.03$ inside $\pm1\sigma$ and $0.13$ at $\pm6\sigma$, so a
``simulator $+$ fitted background'' curve for the $Z$ measures the fit, not the
simulator. A parameter-free sideband subtraction was tried as well and is also
unusable at that $S/B$. The same degeneracy is why the $Z$ is excluded from the
anchor table.""",
    "text: Z now shown")

rep(r"""\caption{Mass response of the fast simulator, in the same layout for the trained
region and the two held-out regions.""",
r"""\caption{Mass response of the fast simulator: the trained region, the two
held-out regions, and the $Z$. The $Z$ panel carries no ratio strip because its
$S/B$ is $0.03$; the comparison there is still shown, but it is dominated by the
fitted background and is not a test of the response.""",
    "caption: mention Z panel")

p.write_text(s, encoding="utf-8", newline="\n")
for st, tag in log: print(f"  {st:5s} {tag}")
