from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/pilot_delphes/calibration/README.md")
t = p.read_text(encoding="utf-8")
old = """## Status

artifact-measured, 2026-10-18. This file is the calibration-data **infrastructure** for the
paired branch; whether the paired branch is needed is decided by the A1 bench probe
(`outputs/cms_Joint/bench_information/structscale/`), and the CMS amplitude itself must still
be set by a CMS data-driven target or a real CMS-simulation sample."""
new = """## Status

artifact-measured, 2026-10-18. This file is feasible calibration-data **infrastructure** for
the paired branch. The A1 bench probe has now decided the question
(`outputs/cms_Joint/bench_information/structscale/`): with a frozen structured shape + ONE
scale, the width is held at the declared calibration by a **one-parameter delivered-width
anchor without any paired data** (pooled width ratio 0.997 [0.992, 1.002] on every seed;
K is constant to 0.5 %), while paired N=1000 also works (1.005) but is unnecessary for the
width. **Therefore this sample is not needed for the CMS width route**; it remains the
end-to-end machinery/data-path test for a paired term, and would become scientifically
relevant only for a real CMS-simulation paired sample or if the response *shape* must be
learned rather than structured (not tested on the bench, where the card shape is the known
answer). It must never set the CMS amplitude (see the domain boundary above)."""
assert old in t
t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("calibration README status updated")
