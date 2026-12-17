import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
log = []

def rep(old, new, tag):
    global s
    if old not in s:
        log.append(("MISS", tag)); return
    s = s.replace(old, new, 1); log.append(("OK", tag))

# ---------- C1: the training set is J/psi only, NOT J/psi + Z ----------
rep(r"The training set is $J/\psi$ and $Z$ only. The $\Upsilon(1S)$ region never enters",
r"""The training set is the $J/\psi$ anchor table: 12 of the 13 anchor bins are
$J/\psi$, and \emph{the $Z$ contributes no bin at all} --- its five $|\eta|$
slices are computed but enter neither the loss nor the truth mixture, because
within one $|\eta|$ slice they all share a single $p_T$ cell. Earlier drafts of
this work said ``$J/\psi$ and $Z$''; the stored fit report
(\texttt{fit\_report\_v6\_ftail06.json}, \texttt{per\_bin}) shows all 12 used
bins in the $J/\psi$ region. The $\Upsilon(1S)$ region never enters""",
    "C1 training set = J/psi only")

rep(r"\caption{The delivered fast simulator, trained on $J/\psi+Z$ anchors only, applied",
    r"\caption{The delivered fast simulator, trained on $J/\psi$ anchors only (the $Z$ contributes no fitted bin), applied",
    "C1b figure caption")

# ---------- C2: the efficiency estimate is not usable ----------
rep(r"""in the inclusive prior, a factor of twelve. The efficiency can nevertheless be
measured from the data/prior ratio: tested on the two observables it was not
fitted on, $y$ and $|\eta|$, it reproduces them to KS $0.17$--$0.36$. What is
missing is not the measurement but its application inside the simulator, and the
residual KS is limited by the single-variable form of the model rather than by
statistics: quadrupling the prior leaves the KS unchanged.""",
r"""in the inclusive prior, a factor of twelve. An efficiency can in principle be
estimated from the data/prior ratio, but that estimate does not survive scrutiny.
After applying it only 5 ($J/\psi$), 17 ($\psi(2S)$) and 185 ($\Upsilon(1S)$) of
the prior events remain, so the KS distances computed on the survivors (0.17--0.36
on $y$) carry no usable meaning, and the ratio itself convolves the generator's
own spectrum with the trigger. Earlier drafts of this work reported those KS
values and attributed the residual to the single-variable form of the model; that
attribution was wrong --- the sample is simply too small. We therefore do not
claim a measured trigger efficiency, and the spectral comparison outside the $Z$
region remains unresolved.""",
    "C2 efficiency is not usable")

# ---------- C3: OTUS is NOT paired training ----------
rep(r"""OTUS learn a mapping between a latent truth space and a detector space
\citep{otus2021}. All of these still train on simulated pairs, i.e.\ on a
detector-simulation prior.""",
r"""OTUS \citep{otus2021} is different in kind: it trains a probabilistic
autoencoder between a theoretical model space and experimental data \emph{without}
simulation information, and identifies the latent space with the theory space.
None of these is the comparison we make here, and we do not claim otherwise.
What is compared in this work is a much simpler object --- a pair-level response
kernel fitted to resonance anchors --- so the honest baselines are the
calibration methods that already exist for exactly this problem: the Rochester
muon momentum calibration, which uses the $Z$ (and $J/\psi$) line shape to correct
momentum scale and resolution with a smooth parameterisation. A Rochester-style
smooth calibration, fitted on the same anchors and given the same information, is
the baseline this work must beat to justify its complexity; that comparison is
not yet done and is the first item of the next stage.""",
    "C3 OTUS / Rochester positioning")

p.write_text(s, encoding="utf-8", newline="\n")
for st, tag in log: print(f"  {st:5s} {tag}")
