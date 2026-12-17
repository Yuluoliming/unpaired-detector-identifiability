from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/known_k_information_2026-10-17.md")
t = p.read_text(encoding="utf-8")
old = """**9.4 The next training experiment, concretely.**
* If Q5 shows a small N* (a few hundred pairs) fixes the forward conditional width:
  implement a paired-reconstruction term in the joint trainer (a `D(z_i) = x_i` term on a
  calibration subset, declared weight) and run the **paired-calibration hybrid** on the
  bench first, then on CMS with a small CMS-simulation paired sample. This is the
  research programme's "simulation-assisted branch" and the only route that makes the
  forward width learned rather than hand-set.
* If Q5 shows no N reaches [0.9, 1.1]: the model class/objective is the limit. Then the
  next training must change the response parameterisation to a physical kernel whose
  amplitude is identified by the conditional peak functional (not a hand scale), or the
  paper adopts the declared-calibration route and drops the "learned width" claim.
* In either case: replicate whatever becomes the main claim across >=5 training seeds
  before quoting it (Q4 is the template), and keep the conditional panel + correlation
  test as the acceptance criteria."""
new = """**9.4 The next training experiment, concretely (written after Q5 landed).** Q5's answer
is not "no N works": the supervised paired-only fit reaches the pre-declared band at
N = 1000, so the data is cheap; what fails is the *joint* objective, which plateaus at
0.88-0.93 when the marginal terms are kept. The next arm should therefore change the
objective composition, not collect more pairs:

1. **Bench first (cheap, decides the design):** a staged paired-calibration arm -
   pretrain on marginals as now, then during the calibration phase **freeze or
   down-weight the marginal terms** relative to the paired NLL, and measure the per-muon
   conditional width, the within-event mass width and the marginal W1 gauges. Q5 says the
   information is there at N ~ 1000; this tests whether the composition is what blocks it.
2. **CMS next (needs a calibration sample):** implement the same paired-reconstruction
   term in `scripts_joint/joint_trainer.py` (a declared-weight `D(z_i) = x_i` term on a
   calibration subset, with the marginal weight staged), and run it with a small
   CMS-simulation paired sample (~10^3 events). Producing that sample is a data task on
   the Linux VM; the alternative is to declare the Delphes pilot a surrogate calibration
   with the domain-shift caveat. This is the research programme's "simulation-assisted
   branch" and the only route that makes the forward width learned rather than hand-set.
3. **Keep the hand-calibrated 1.10 kernel as a declared calibration/fallback**, not as a
   learning target (its 0.995-1.007x Upsilon width is the number to beat).
4. **Replicate any new main claim across >=5 training seeds** before quoting it (Q4 is
   the template), and keep the conditional panel + mu-/mu+ correlation test as the
   acceptance criteria, with the encoder metric retired as a headline."""
assert old in t
t = t.replace(old, new)
# at-a-glance Q5 row
t = t.replace("| Q5 | how many paired events fix the forward width? | [[Q5]] |",
              "| Q5 | how many paired events fix the forward width? | data sufficient at **N~1000** (supervised 1.048 in band) but the joint marginal+paired objective plateaus at **0.926 [0.881,0.950]** - the objective composition, not the budget, is the limit |")
p.write_text(t, encoding="utf-8")
print("updated 9.4 and Q5 row")
