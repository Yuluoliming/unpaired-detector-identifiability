from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/known_k_information_2026-10-17.md")
t = p.read_text(encoding="utf-8")
start = t.index("**9.4 The next training experiment, concretely.**")
end = t.index("## Figures")
old = t[start:end]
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
4. **Replicate any new main claim across at least five training seeds** before quoting it
   (Q4 is the template), and keep the conditional panel + mu-/mu+ correlation test as the
   acceptance criteria, with the encoder metric retired as a headline.

"""
t = t.replace(old, new)
t = t.replace("| Q5 | how many paired events fix the forward width? | [[Q5]] |",
              "| Q5 | how many paired events fix the forward width? | data sufficient at **N~1000** (supervised 1.048 in band) but the joint marginal+paired objective plateaus at **0.926 [0.881,0.950]** - the objective composition, not the budget, is the limit |")
p.write_text(t, encoding="utf-8")
print("updated 9.4 and Q5 row; new file len", len(t))
