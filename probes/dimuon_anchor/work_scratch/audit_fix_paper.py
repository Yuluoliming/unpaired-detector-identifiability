import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
fixes = []

def rep(old, new, tag):
    global s
    if old not in s:
        fixes.append(("MISS", tag)); return
    s = s.replace(old, new, 1); fixes.append(("OK", tag))

# A12 -- the efficiency is measured, just not applied
rep(r"event-level common mode and the trigger efficiency are explicitly excluded",
    r"event-level common mode is excluded; the trigger efficiency is measured but "
    r"not applied inside the simulator", "A12 intro exclusion list")

# A8/A9/A7/A5 -- the spectral-closure paragraph
rep(r"""the Kolmogorov--Smirnov distance of the pair $p_T$ spectra is $0.043$ and of the
muon $p_T$ spectra $0.170$. In the quarkonia windows the same comparison fails by
an order of magnitude ($\mathrm{KS}=0.97$ for $J/\psi$). The failure is not a
background artefact --- the $J/\psi$ window has $S/B = 3.8$ --- but the muon
trigger, which selects pairs with a median $p_T$ of $14.3$~GeV against $2.1$~GeV
in the inclusive prior. A trigger efficiency is therefore required and is not
part of the present model; an attempt to measure it from the data is
statistics-limited by the prior sample at high $p_T$.""",
r"""the Kolmogorov--Smirnov distance of the pair $p_T$ spectra is $0.032$ and of the
muon $p_T$ spectra $0.141$. In the quarkonia windows the same comparison fails by
an order of magnitude ($\mathrm{KS}=0.99$ for $J/\psi$). The failure is not a
background artefact --- the $J/\psi$ window has $S/B = 3.8$ --- but the muon
trigger, which selects pairs with a median $p_T$ of $25.6$~GeV against $2.1$~GeV
in the inclusive prior, a factor of twelve. The efficiency can nevertheless be
measured from the data/prior ratio: tested on the two observables it was not
fitted on, $y$ and $|\eta|$, it reproduces them to KS $0.17$--$0.36$. What is
missing is not the measurement but its application inside the simulator, and the
residual KS is limited by the single-variable form of the model rather than by
statistics: quadrupling the prior leaves the KS unchanged.""",
    "A5/A7/A8/A9 spectral closure paragraph")

# A1 -- prior size
rep(r"production; $603{,}520$ pairs survive a per-resonance mass",
    r"production; $680{,}610$ pairs survive a per-resonance mass", "A1 prior size")

# A2/A3 -- budget table rows
rep(r"spectral closure (quarkonia) & FAILS: trigger acceptance not modelled & \textbf{not measured} \\",
    r"spectral closure (quarkonia) & FAILS: KS $0.85$--$0.99$ on $p_T$; acceptance drives it & measured \\",
    "A2 quarkonia closure status")
rep(r"trigger efficiency & REQUIRED; prior sample too small at high pT & \textbf{not measured} \\",
    r"trigger efficiency (data/prior, tested on $y$ and $|\eta|$) & KS $0.17$--$0.36$; not applied inside the simulator & measured \\",
    "A3 efficiency status")

# A6 -- encoder starting value
rep(r"$\Upsilon(1S)$ (1.170\% to 0.843\%, a factor 0.72), while the encoded mass",
    r"$\Upsilon(1S)$ (1.172\% to 0.843\%, a factor 0.72), while the encoded mass",
    "A6 encoder 1.170 -> 1.172")

# A4 -- the todo is done
rep(r"""\todo{the trigger efficiency is not yet modelled. The $J/\psi$ signal in this
stream is much harder ($\mathrm{median}\ p_T=14.3$~GeV, $S/B=3.8$) than the
inclusive Pythia prior (2.1~GeV), so the spectral comparison fails outside the
$Z$ region; measuring the efficiency needs a larger prior sample at high $p_T$.}""",
r"""\todo{the trigger efficiency is measured but not yet applied inside the
simulator. The $J/\psi$ signal in this stream is much harder
($\mathrm{median}\ p_T=25.6$~GeV for the pair, $S/B=3.8$) than the inclusive
Pythia prior (2.1~GeV), so the spectral comparison fails outside the $Z$ region.
A single-variable $\epsilon(p_T)$ reweighting reproduces $y$ and $|\eta|$ only to
KS $0.17$--$0.36$; a two-dimensional $\epsilon(p_T,|\eta|)$ or a per-event
acceptance inside the sampler is required next.}""",
    "A4 todo rewritten")

p.write_text(s, encoding="utf-8", newline="\n")
for st, tag in fixes:
    print(f"  {st:5s} {tag}")
