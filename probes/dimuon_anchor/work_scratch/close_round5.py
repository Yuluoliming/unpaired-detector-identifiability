"""Close the loop: two limitations into the abstract, and the round into AUDIT.md.

The abstract reports the gauge and the tail. Two more limitations are now measured and
must appear where a reader will see them:
  * the global mass peak is 28% wider than the data's, and the angular cap responsible
    is identified;
  * the per-muon angles carry an unconstrained common offset of ~22 mrad in eta and
    ~27 mrad in phi, because a common boost changes the pair rapidity but not its mass.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

old = (r"""Scored instead in units of a measured noise floor and a measured identity baseline
--- the construction used by the OTUS study, where the reference fluctuation is common
to both and cancels --- the simulator closes $93\%$ of the available headroom on the
$J/\psi$ core mass distribution --- gauges of $0.061$ on the KS distance and $0.067$ on
the Wasserstein distance --- against OTUS's $0.125$ on the same quantity. The pass count
was measuring the anchor, not the model.""")

new = (r"""Scored instead in units of a measured noise floor and a measured identity baseline
--- the construction used by the OTUS study, where the reference fluctuation is common
to both and cancels --- the simulator closes $93\%$ of the available headroom on the
$J/\psi$ core mass distribution --- gauges of $0.061$ on the KS distance and $0.067$ on
the Wasserstein distance --- against OTUS's $0.125$ on the same quantity. The pass count
was measuring the anchor, not the model.

Two limitations survive all of this and are quantified rather than left implicit. The
simulator's global mass peak is $28\%$ wider in FWHM than the data's, traceable to a
component angular scale capped three orders of magnitude above the measured resolution;
tightening that cap halves the defect and costs seven closure slices, so the trade is
reported and not resolved by preference. And the per-muon angles carry a common offset
of about $22$~mrad in $\eta$ and $27$~mrad in $\phi$ that the mass cannot constrain,
because a common boost changes the pair rapidity and a common rotation changes its
azimuth while leaving the invariant mass fixed.""")

assert old in s, "abstract paragraph not found"
s = s.replace(old, new, 1)
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("abstract: two limitations added")

# --- AUDIT.md
a = pathlib.Path("AUDIT.md")
t = a.read_text(encoding="utf-8")
t += """

---

## Round 5 -- the delivered simulator, end to end

Triggered by a user figure showing a mass peak that appeared badly distorted.

| finding | evidence | disposition |
| --- | --- | --- |
| the figure subtracted sidebands from the data, which removes the data's own tails and makes the model look broad | `shape_with_background.json` | figure regenerated: background added to the simulation, both distributions intact |
| over the full window the shape comparison is background-limited (model spread 0.037 core / 0.079 high against a 0.07 effect) | `background_model_sensitivity.json` | stated as a limit, not as a model defect |
| inside +/-60 MeV the peak is directly visible: mode -3.2 MeV, FWHM +28% | `core_shape_compare.json` | added to the paper as a limitation |
| the cause is `sig_hi = (0.06, 0.35, 0.35)` -- angular scales capped 3500x above the physical resolution | residual kurtosis 2.8, skew +0.85 at high eta | identified, documented |
| tightening the cap to 0.01 gives FWHM +11% and mode -0.7 MeV but costs seven closure slices | `v22_tradeoff.json` | recorded; delivered model unchanged |
| per-muon eta and phi carry a common offset of -22 / -27 mrad that the mass cannot see | `fastsim_demo.py` output | stated in the abstract and the deliverable |
| adding a domain guard to FastSimulator broke the closure pipeline (7.8% of muons rejected) | ValueError in validate_hist | guard made opt-in; `FastSimulator.delivered()` is the guarded entry point |
| seven input-path defects were found building the contract: q=0, log(pt)/5, observed-vs-rebuilt truth, three background treatments, muon-level domain, boundary tolerance | `FASTSIM.md` section on the bugs | all fixed; the analysis numbers were re-derived |
"""
a.write_text(t, encoding="utf-8", newline="\n")
print("AUDIT.md: round 5 appended")
