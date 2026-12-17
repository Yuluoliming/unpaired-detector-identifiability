import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")

# --- Results: a new subsection on the generator-side prior ---
anchor = r"\subsection{What is not identifiable}"
new_sub = r"""\subsection{A generator-side prior, and what it needs}
The truth prior used above is built from the observed pair kinematics. We also
produced an independent prior from first principles: $Z\to\mu^+\mu^-$ from
Madgraph5\_aMC@NLO 3.5.8 ($\sigma=1362$~pb, $10^{5}$ events, matrix element) fed
through Pythia 8.318 for the shower and hadronisation, and $J/\psi$,
$\psi(2S)$, $\Upsilon(1S)$ and $\Upsilon(2S)$ from Pythia's dedicated
\texttt{Onia:all(3S1)} production; $603{,}520$ pairs survive a per-resonance mass
window.

Two things are needed before this prior can serve as $z$-space training data.
First, a mass window: the $Z$ process carried only a lower invariant-mass cut, so
the propagator tail produced events up to $\sim670$~GeV and the truth mass
deviation reached 577~GeV. Second, acceptance reweighting: the generator covers a
far softer spectrum than this trigger stream (median pair $p_T$ 2.05~GeV against
26.08~GeV for $J/\psi$, a factor 12.7; $4.4$ for $\Upsilon(1S)$), while the $Z$
prior needs none (ratio 0.97). Trained on the unweighted prior the closure
collapses to 1/36; with acceptance reweighting it recovers to 28/36, at parity
with the data-derived truth (29/36). We therefore quote the reweighted variant
only as a demonstration, and state explicitly that its truth is no longer purely
generator level.

The prior also provides an independent check of the $Z$ line shape: at generator
level the $Z$ peak sits at $90.79$~GeV, against $90.81$~GeV measured in data, a
$0.02\%$ difference. The $0.42\%$ offset from the PDG mass is therefore a
QED-final-state-radiation effect rather than a detector momentum-scale bias,
without invoking any detector assumption.

""" + anchor
assert anchor in s
s = s.replace(anchor, new_sub, 1)

# --- Methods: replace the old truth-prior paragraph ---
old_met = r"""\paragraph{Truth prior.} Pythia 8.318 minimum-bias for the quarkonia (yields
$1.35\times10^{-3}$, $1.44\times10^{-4}$ and $5.6\times10^{-5}$ per inelastic
event) and \texttt{WeakSingleBoson} for the $Z$; $181{,}553$ truth pairs. The
prior supplies the truth \emph{shape} only; the response is never trained on it."""
new_met = r"""\paragraph{Truth prior.} Two independent routes. (i) Generator level:
Madgraph5\_aMC@NLO 3.5.8 for $Z\to\mu^+\mu^-$ showered by Pythia 8.318, and
Pythia's dedicated \texttt{Onia:all(3S1)} production for the quarkonia, which
yields 0.85 $J/\psi$ per event against $1.35\times10^{-3}$ in minimum bias, a
factor 628. (ii) Data level: the truth kinematics are rebuilt from the observed
pairs at the PDG mass, which folds the trigger acceptance in. The delivered
model uses route (ii); route (i) is reported with acceptance reweighting. In
neither case is the response fitted with a per-sample likelihood on the prior."""
assert old_met in s
s = s.replace(old_met, new_met)
p.write_text(s, encoding="utf-8", newline="\n")
print("paper updated with the generator prior")
