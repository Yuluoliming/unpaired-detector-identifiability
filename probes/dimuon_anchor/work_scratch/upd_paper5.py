import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
subs = [
 ("reproduces the per-slice mass\nresolution in 28 of 36 kinematic slices within\n10\\%, and predicts the held-out $\\Upsilon(1S)$ resolution to 1.6\\% and its\nmomentum scale to $0.005$ percentage points.",
  "reproduces the per-slice mass\nresolution in 29 of 36 kinematic slices within\n10\\%, and reproduces the held-out $\\Upsilon(1S)$ resolution with a median ratio\nof $1.004$ (7 of 10 slices within 10\\%) and its momentum scale to $0.005$\npercentage points."),
 ("$J/\\psi$ & 16 & 14 & 0.975 & trained \\\\",
  "$J/\\psi$ & 16 & 13 & 1.023 & trained \\\\"),
 ("$\\psi(2S)$ & 10 & 8 & 0.964 & held out (interpolation) \\\\",
  "$\\psi(2S)$ & 10 & 9 & 1.009 & held out (interpolation) \\\\"),
 ("$\\Upsilon(1S)$ & 10 & 6 & 0.984 & held out (extrapolation) \\\\",
  "$\\Upsilon(1S)$ & 10 & 7 & 1.004 & held out (extrapolation) \\\\"),
 ("total & 36 & 28 & --- & \\\\", "total & 36 & 29 & --- & \\\\"),
 ("the residual drops in every region, most strongly in the held-out\n$\\Upsilon(1S)$ (1.668\\% to 1.204\\%, a factor 0.72), while the encoded mass\nreproduces the resonance mass exactly.",
  "the residual drops in every region: $1.155\\%\\to0.990\\%$ for $J/\\psi$,\n$1.194\\%\\to0.984\\%$ for $\\psi(2S)$ and $1.170\\%\\to0.843\\%$ (a factor 0.72) in\nthe held-out $\\Upsilon(1S)$, while the encoded mass reproduces the resonance\nmass exactly. The $x\\to z\\to x$ cycle widens the peak by 0.994--1.005 and\nshifts it by KS 0.002--0.003, so the pair of maps is information preserving."),
]
for old, new in subs:
    if old not in s:
        print("MISS:", old[:60].replace("\n"," "))
    s = s.replace(old, new)
# add the tail-retraining finding to the discussion
anchor = r"\todo{the trigger efficiency is not yet modelled."
tail_note = r"""The tail weight is not separable from the core width: at fixed model the
$J/\psi$ anchor prefers a tail fraction near zero, but retraining with the cap
lowered to 0.02 makes every slice wider (24/36) because the optimiser compensates
in the core. The delivered model uses 0.06, which closes 29/36; the sensitivity
of $\sigma_m$ to the whole tail prior range is $\pm5.5\%$, i.e. 55\% of the 10\%
tolerance.

\todo{the trigger efficiency is not yet modelled."""
s = s.replace(anchor, tail_note, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("paper numbers updated")
