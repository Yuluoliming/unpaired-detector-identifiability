import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
old = r"""OTUS learn a mapping between a latent truth space and a detector space
\citep{otus2021}. All of these still train on simulated pairs, i.e.\ on a
generator-level and a simulator-level sample of the \emph{same} events."""
new = r"""OTUS \citep{otus2021}, which trains a probabilistic autoencoder directly between
a theoretical-model space and experimental data \emph{without} using simulation
information. Earlier drafts of this work described OTUS as training on simulated
pairs; that was wrong. Neither OTUS nor the other transport models is the
comparison we make here, and we make no claim about their paired-data needs.

The object we fit is much simpler: a pair-level response kernel constrained by
resonance masses. For exactly this problem there is already a mature approach ---
the Rochester muon momentum calibration, which uses the $Z$ (and $J/\psi$) line
shapes to correct momentum scale and resolution with a smooth parameterisation.
A Rochester-style smooth calibration, fitted on the same anchors with the same
information, is therefore the baseline this work has to beat; that comparison is
not yet done and is the first item of the next stage."""
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("C3 applied")
