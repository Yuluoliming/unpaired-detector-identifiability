import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
log=[]
def rep(o,n,t):
    global s
    if o not in s: log.append(("MISS",t)); return
    s = s.replace(o,n,1); log.append(("OK",t))

rep(r"""We show that the core of the dimuon
response --- the momentum scale and the core resolution as a function of
$|\eta|$ and $p_T$ --- can be identified from real CMS open data using only known
resonance masses as absolute anchors, with no paired samples and no detector
simulation. Trained on $J/\psi$ anchors alone (the $Z$ contributes no usable
bin), the learned response reproduces the per-slice mass resolution in 22 of 36
kinematic slices within 10\%; 9 of those are the slices the model was fitted
on, and of the 24 held-out slices 13 close within 10\%.""",
r"""We ask how much of the dimuon response a set of
known resonance masses can constrain in real CMS open data, with no paired samples
and no detector simulation. Fitting an anchor-derived response to the $J/\psi$
resonance alone (the $Z$ contributes no usable bin), 22 of 36 kinematic slices
reproduce the measured mass resolution within 10\%; 9 of those are slices the
model was fitted on, and of the 24 held-out slices 13 close. A five-parameter
analytic family of Rochester form, given no more information, passes 80\% of the
held-out slices against the network's 50\% --- so what binds here is the
information in the anchors, not the capacity of the model, and the network's role
is to express structure a rigid family cannot, not to win the comparison.""",
    "abstract reframe")

rep(r"""The mass peak
alone cannot separate the per-muon momentum and angular resolutions: two
responses whose momentum errors differ by a factor of two reproduce the same""",
r"""The mass peak
alone does not separate the per-muon momentum and angular resolutions: two
responses whose momentum errors differ by a factor of two reproduce the same""",
    "abstract nuance")

p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
for st,t in log: print(f"  {st:5s} {t}")
