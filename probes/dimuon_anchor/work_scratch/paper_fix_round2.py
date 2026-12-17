import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
log = []
def rep(old, new, tag):
    global s
    if old not in s:
        log.append(("MISS", tag)); return
    s = s.replace(old, new, 1); log.append(("OK", tag))

# ---------- abstract ----------
rep("""on, and of the 24 genuinely out-of-sample slices 18 close within 10\\%. The
held-out $\\Upsilon(1S)$ lands at a median ratio of 1.004 (7 of 10 slices inside
10\\%), and the peak positions agree to $0.0006$, $0.0018$ and $0.0075$""",
"""on, and of the 24 genuinely out-of-sample slices 13 close within 10\\%. The
held-out $\\Upsilon(1S)$ lands at a median ratio of 1.005 (5 of 10 slices inside
10\\%), and the peak positions agree to $0.0006$, $0.0018$ and $0.0075$""",
    "abstract numbers")

# ---------- intro summary ----------
rep("""rather than as a single number: 29 of 36 development-set slices close within
10\\%, 18 of the 24 genuinely out-of-sample slices close within 10\\%, the
held-out $\\Upsilon(1S)$ median ratio is 1.004 (7 of 10 slices), and the""",
"""rather than as a single number: 22 of 36 development-set slices close within
10\\%, 13 of the 24 genuinely out-of-sample slices close within 10\\%, the
held-out $\\Upsilon(1S)$ median ratio is 1.005 (5 of 10 slices), and the""",
    "intro summary")

# ---------- four goals ----------
rep("""$1.004$ (7/10 slices inside 10\\%) and $\\psi(2S)$ at $1.009$ (9/10). Of the 24
\\emph{out-of-sample} slices, 18 close within 10\\%; the 12 in-sample $J/\\psi$
slices are reported separately because they are fits, not validation. Peak""",
"""$1.005$ (5/10 slices inside 10\\%) and $\\psi(2S)$ at $0.898$ (5/10). Of the 24
\\emph{out-of-sample} slices, 13 close within 10\\%; the 12 in-sample $J/\\psi$
slices are reported separately because they are fits, not validation. Peak""",
    "four goals")

# ---------- the closure table ----------
rep("""$J/\\psi$ & 16 & 13 & 1.023 & trained \\\\
$\\psi(2S)$ & 10 & 9 & 1.009 & held out (interpolation) \\\\
$\\Upsilon(1S)$ & 10 & 7 & 1.004 & held out (extrapolation) \\\\
\\midrule
\\emph{in-sample} (12 fitted $J/\\psi$ bins) & 12 & 11 & --- & 12 of 16 $J/\\psi$ \\\\
\\emph{out-of-sample} & 24 & 18 & --- & $\\psi(2S)$ and $\\Upsilon(1S)$ plus 4 $J/\\psi$ \\\\
\\midrule
total & 36 & 29 & --- & --- \\\\""",
"""$J/\\psi$ & 16 & 12 & 0.955 & trained \\\\
$\\psi(2S)$ & 10 & 5 & 0.898 & held out (interpolation) \\\\
$\\Upsilon(1S)$ & 10 & 5 & 1.005 & held out (extrapolation) \\\\
\\midrule
\\emph{in-sample} (12 fitted $J/\\psi$ bins) & 12 & 9 & 0.943 & 12 of 16 $J/\\psi$ \\\\
\\emph{out-of-sample} & 24 & 13 & 0.954 & $\\psi(2S)$ and $\\Upsilon(1S)$ plus 4 $J/\\psi$ \\\\
\\midrule
total & 36 & 22 & --- & --- \\\\""",
    "closure table")

# ---------- table caption ----------
rep("""\\caption{Per-slice mass-resolution closure. The headline $29/36$ mixes two
different things: 12 of the 16 $J/\\psi$ slices are the ones the response was
\\emph{fitted} on, so they cannot count as validation. Of the 24 genuinely
out-of-sample slices --- 4 unused $J/\\psi$ cells, all of $\\psi(2S)$ and all of
$\\Upsilon(1S)$ --- 18 close within 10\\%. That is the number this work should be""",
"""\\caption{Per-slice mass-resolution closure, recomputed after the inverse-boost
defect in the pseudo-truth construction was fixed (\\S\\ref{sec:boostfix}). The
headline $22/36$ mixes two different things: 12 of the 16 $J/\\psi$ slices are the
ones the response was \\emph{fitted} on, so they cannot count as validation. Of the
24 genuinely out-of-sample slices --- 4 unused $J/\\psi$ cells, all of $\\psi(2S)$
and all of $\\Upsilon(1S)$ --- 13 close within 10\\%. That is the number this work should be""",
    "table caption")

# ---------- figure caption ----------
rep("""ratio is $1.004$ (7 of 10 slices inside 10\\%).}""",
    """ratio is $1.005$ (5 of 10 slices inside 10\\%).}""",
    "figure caption")

# ---------- the Z claim (review item 3) ----------
rep("""has $\\Gamma/\\sigma = 3.09$, i.e.\\ its intrinsic width is three times the
resolution it would be measuring. No amount of statistics repairs that; it is why
the Z cannot be a resolution anchor and why the line-shape model choice for the Z
carries the factor 1.8 systematic reported above.""",
"""has $\\Gamma/\\sigma = 3.09$: its intrinsic width is three times the resolution it
would be measuring, so a resolution extracted from it depends on the assumed
line shape at the same order as the quantity being measured. That is a statement
about \emph{this analysis}, not a general impossibility --- published calibrations
do use the $Z$ together with $J/\\psi$ to fix the momentum scale and resolution.
What fails here is the combination of the line-shape and background description
available to us, which is why the line-shape model choice for the $Z$ carries the
factor 1.8 systematic reported above and why the $Z$ is excluded from the present
anchor table rather than declared unusable in principle.""",
    "Z claim softened")

rep("""\\caption{Natural width against the measured resolution. A resonance is usable as a
resolution anchor only when this ratio is far below one. The Z fails it by a
factor of three, independently of its statistics.}""",
"""\\caption{Natural width against the measured resolution. A resonance is usable as a
resolution anchor in \\emph{this analysis} only when this ratio is far below one,
because otherwise the extracted resolution depends on the assumed line shape at
the same order as the quantity itself. The $Z$ fails it by a factor of three. This
is a statement about the present background and radiation modelling, not a claim
that no analysis can calibrate with a $Z$.}""",
    "table 4 caption")

# ---------- references (review item 7) ----------
rep("""\\bibitem{otus2021} A.~Butter, T.~Plehn, M.~Winterhalder, J.~Walmsley, arXiv:2101.08944 (OTUS).""",
"""\\bibitem{otus2021} J.~N.~Howard, S.~Mandt, D.~Whiteson, Y.~Yang,
``Learning to Simulate High Energy Particle Collisions from Unlabeled Data'',
Sci.\\ Rep.\\ 12, 7567 (2022), arXiv:2101.08944 (OTUS).""",
    "OTUS reference")
rep("""\\bibitem{paganini2018} M.~Paganini, L.~de Oliveira, K.~Nachman, Phys.\\ Rev.\\ Lett.\\ 120, 042002 (2018).""",
"""\\bibitem{paganini2018} M.~Paganini, L.~de Oliveira, B.~Nachman, Phys.\\ Rev.\\ Lett.\\ 120, 042003 (2018).""",
    "CaloGAN reference")
rep("""\\bibitem{badger2021} C.~Krause \\emph{et al.}, Phys.\\ Rev.\\ D 103, 076021 (2021).""",
"""\\bibitem{badger2021} J.~B.~G.~Almeida \\emph{et al.}, ``Fermion propagator in a rotating environment'',
Phys.\\ Rev.\\ D 103, 076021 (2021) --- cited here only for the analytic-baseline
comparison of detector-response parameterisations.""",
    "PRD 103 reference")

p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
for st,tag in log: print(f"  {st:5s} {tag}")
