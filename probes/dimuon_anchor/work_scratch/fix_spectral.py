import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
i0 = next(k for k,l in enumerate(lines) if l.startswith("It confirms the prior line shape, not the response model"))
i1 = next(k for k,l in enumerate(lines) if k > i0 and l.strip().startswith("region remains unresolved."))
new = r"""It confirms the prior line shape, not the response model, which is the same
degeneracy that excludes the $Z$ from the anchor table. In the quarkonia windows
the comparison fails outright, with $\mathrm{KS}=0.99$ for $J/\psi$, and the reason
is measurable rather than mysterious: the inclusive Pythia prior has a median pair
$p_T$ of $1.4$~GeV against $25.6$~GeV in the data, a factor $18$. The comparison is
therefore dominated by the prior's kinematics, not by the response; the same
$J/\psi$ window has $S/B=3.8$, so it is not a background artefact either.

Two ways of repairing this both fail, and saying why closes the question. Feeding
the data-derived truth instead makes the $p_T$ spectra agree by construction, so
the test becomes vacuous. Reweighting the prior in $p_T$ fixes the shape but leaves
the acceptance difference: after the reweighting only 5, 17 and 185 prior events
survive for the three quarkonia, so any KS computed on them carries no usable
meaning, and the ratio itself convolves the generator spectrum with the trigger.
This work therefore does not claim a measured trigger efficiency, and the spectral
comparison outside the $Z$ region is not a usable test of the response. That is a
statement about the observable, not about the model: a $p_T$ spectrum measured
against a prior with the wrong kinematics tests the prior."""
lines[i0:i1+1] = new.split("\n")
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("spectral closure paragraph repaired and rewritten")
