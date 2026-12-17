import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")

# 1) replace the encoder TODO in Discussion with the measured result
old_todo = r"""\todo{an encoder $x\to z$ is under construction. A pair-level mass-constrained
fit was tested and made the per-muon $p_T$ residual 1.59 times worse, because the
mass error is dominated by angular resolution rather than by a common momentum
scale.}"""
new_todo = r"""An encoder is delivered as a constrained kinematic fit at the pair level. A
first version used a single common $p_T$ scale and made the per-muon $p_T$
residual \emph{worse} (1.575\% to 2.512\%); the cause was that the prior widths
were taken from the core component of the scale mixture instead of the model's
total dispersion, which is 1.3--1.9 times wider. Using the total dispersion in a
four-parameter fit (common scale, $p_T$ asymmetry and both opening angles) the
residual drops in every region, most strongly in the held-out
$\Upsilon(1S)$ (1.668\% to 1.204\%, a factor 0.72), while the encoded mass
reproduces the resonance mass exactly.
\todo{the trigger efficiency is not yet modelled. The $J/\psi$ signal in this
stream is much harder ($\mathrm{median}\ p_T=14.3$~GeV, $S/B=3.8$) than the
inclusive Pythia prior (2.1~GeV), so the spectral comparison fails outside the
$Z$ region; measuring the efficiency needs a larger prior sample at high $p_T$.}"""
assert old_todo in s
s = s.replace(old_todo, new_todo)

# 2) add a spectral-closure paragraph after the information-budget subsection
anchor = r"""\subsection{What is not identifiable}"""
spectra = r"""\subsection{Spectral closure and its limit}
Feeding the Pythia prior through the response and comparing with
sideband-subtracted data closes in the $Z$ region, where the signal dominates:
the Kolmogorov--Smirnov distance of the pair $p_T$ spectra is $0.043$ and of the
muon $p_T$ spectra $0.170$. In the quarkonia windows the same comparison fails by
an order of magnitude ($\mathrm{KS}=0.97$ for $J/\psi$). The failure is not a
background artefact --- the $J/\psi$ window has $S/B = 3.8$ --- but the muon
trigger, which selects pairs with a median $p_T$ of $14.3$~GeV against $2.1$~GeV
in the inclusive prior. A trigger efficiency is therefore required and is not
part of the present model; an attempt to measure it from the data is
statistics-limited by the prior sample at high $p_T$.

\subsection{What is not identifiable}"""
assert anchor in s
s = s.replace(anchor, spectra, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("paper updated with encoder + spectra results")
