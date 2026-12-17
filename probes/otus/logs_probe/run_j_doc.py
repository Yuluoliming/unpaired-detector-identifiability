from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/run_j_structscale_2026-10-18.md")
t = p.read_text(encoding="utf-8")
old = """## 4. CMS training arms (Run J)

(see next section — filled when the runs finish)
"""
new = """## 4. CMS training arms (Run J)

Three 20-epoch stage-1 runs on the CMS open-data joint model, differing only in how the one
structured amplitude scale is handled (all: frozen kneeStd kernel shape, mean map absent,
scale init 1.10, clamp [0.5, 2.0], same data/loss/schedule/selection; each run's own
`structured_scale` history records the trajectory). `Run_H_kneeAmp` (frozen 1.10, existing)
is the reference. Readout: the project's component-resolved Upsilon 1S fitter (memory §1.69
convention) and the response scorecard's Axis-R within-z ratios.

| run | scale (init 1.10) | Upsilon 1S / CMS | J/psi within-z / required | Z within-z / required |
|---|---|---|---|---|
| `Run_H_kneeAmp` frozen declared calibration (reference) | 1.10 frozen | **0.995-1.007** | 0.836 | 1.243 |
| `Run_J_structscale` marginal objective only | **0.926** | 0.871 | 0.720 | 1.072 |
| `Run_J_structscale_anchor` + declared width anchor, weight 20 | **1.0585** | 0.965 | 0.806 | 1.197 |
| `Run_J_structscale_paired` + paired NLL on the Delphes surrogate (machinery demo) | **0.9985** | 0.918 | 0.761 | 1.132 |

Read (artifact-measured; single seed each, exploratory):

1. **The marginal objective drags the single scale down** from the declared 1.10 to 0.926 in
   20 epochs (still descending), and the delivered widths follow: 1S 0.871, J/psi 0.720, Z
   1.072. This reproduces on CMS the bench A1 result (`structscale_marginal` s -> 0.822): a
   structured shape **alone does not hold the width**; the width bias is smaller than the
   free per-event channel's (0.699-0.847 five-seed range) but still present.
2. **The declared width anchor (weight 20) resists the drag** — the scale settles at 1.0585
   and the delivered widths move most of the way back (1S **0.965**, J/psi 0.806, Z 1.197),
   close to the reference. **But the anchor's own pre-declared criterion fails:** its
   injected-RMS/target ratio ends at 1.444 (J/psi) and 1.357 (Z), outside the required
   [0.90, 1.10]. So the anchor helps the observable while its internal functional disagrees —
   the same "statistic vs quantity" failure class the width line recorded in memory
   §1.58-§1.60, now in the structured-scale parameterisation. The anchor is therefore
   **not certified** as a width keeper: its target derivation (A = 1.434 x measured
   within-std / mass) is not consistent with the structured kernel's per-region injection
   (the J/psi-Z requirement tension of §1.57 is not resolved by one scale).
3. **The paired NLL on the Delphes surrogate drives the scale toward ~1.0** (final 0.9985)
   and gives 1S 0.918 — between the two. This is the empirical demonstration of the
   documented domain boundary: the surrogate does **not** imply the CMS-declared amplitude
   (1.10), so it cannot be used to set the CMS width. The machinery itself works end-to-end
   (2000 pairs, jpsi+z, lognormal NLL, history keys populated).
4. **No trained arm beats simply freezing the declared calibration.** The only arm at the
   reference width is the frozen 1.10 kernel. The honest reading: with the current objectives
   and no real CMS-simulation pairs, the response width should be **declared (frozen)**; the
   learned-width route requires (a) a correct anchor functional (not yet built) or (b) a real
   CMS-simulation paired sample (bench Q5/Q7/Q8 show ~1000 pairs suffice and land in band).

Caveats: single seed per arm (exploratory; the frozen reference itself varies 0.699-0.847
across seeds in the *trainable* configuration, so these deltas need replication before a main
claim); stage-1 only; the 1S readout is an out-of-training-region transfer; Upsilon was never
opened by any run.
"""
assert old in t
t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("Run J section written")
