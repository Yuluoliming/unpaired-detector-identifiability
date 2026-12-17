from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/structured_width_target_2026-10-18.md")
t = p.read_text(encoding="utf-8")

# --- Result 2 heading + correction note + bullets
t = t.replace(
"## Result 2 - the target bookkeeping mixes estimators (the largest single effect)\n\nAt a fixed scale (s = 1.0, filtered ensemble) the same delivered response implies very\ndifferent amplitudes depending on which estimator the target uses:",
"""## Result 2 - estimator conventions disagree by up to 1.65x (correction 2026-10-19)

**Correction.** An earlier version of this section said the response scorecard's delivered
`within_std_rms_gev` was a mean-of-stds. That is wrong (source-verified): `response_scorecard.py`
line 296 computes `sigma_only = sqrt(max(within_variance_mean_gev2, 0))` and
`fixed_z_noise_budget.py` computes `sigma_noise_only = sqrt(max(sigma_native^2 - sigma_zero^2, 0))`,
i.e. the scoring script is variance-consistent RMS. The mixing was introduced by the later
*analysis* scripts: `structured_width_ladder.py` and `structured_shape_scan.py` use
`within_std_mean_gev` (mean of per-event sample stds) and compare it to `required_std`
(a variance-derived quantity). The estimator sensitivity below is real, but its location is the
analysis layer, not the scoring script.

At a fixed scale (s = 1.0, filtered ensemble) the same delivered response implies very
different amplitudes depending on which estimator the target uses (columns: the mean-std
convention used by the ladder; the RMS convention used by the scorecard and implied by
`required_std`; the robust convention):""")

t = t.replace(
"""* The project's `required_std_gev` is a **marginal-variance excess** (sqrt of a variance
  difference) while the response scorecard's delivered `within_std_rms_gev` is the **mean of
  per-event sample stds** - the two differ by Jensen's inequality because the per-event width
  distribution is heavy-tailed (the kernel's pT dependence is unbounded above the knee). In the
  consistent variance convention the single scale at s = 1.0 is ~1.33x (J/psi) to ~1.27x (Z)
  too wide; in the mean-std convention it is 1.13x/1.19x too wide.
* The robust convention disagrees most (J/psi 1.28 vs Z 0.80, spread **1.60x**) because the
  required robust/std ratios differ region-wise (J/psi 1.26, Z 0.88) while the model's
  delivered robust/std is ~0.78 (J/psi) - a tail-shape mismatch, not a scale problem.
* Consequence: no anchor functional can be "correct" while the target and the delivered
  statistic are expressed in different estimators. This is the clean explanation of the
  Run J anchor failure (its injected-sigma target with the A = 1.434 constant implies
  s ~ 0.76-0.81, while the delivered-width targets imply 0.86-0.90 in the mean-std convention;
  the anchor equilibrium 1.0585 was a compromise between the marginal pull and a target in the
  wrong units).""",
"""* The estimators themselves disagree because the per-event width distribution is
  heavy-tailed (the kernel's pT dependence is unbounded above the knee): mean-of-stds is a
  concave (Jensen-suppressed) statistic relative to RMS = sqrt(mean variance). In the consistent
  RMS convention the single scale at s = 1.0 is ~1.33x (J/psi) to ~1.27x (Z) too wide; in the
  mean-std convention it is 1.13x/1.19x too wide.
* The robust convention disagrees most (J/psi 1.28 vs Z 0.80, spread **1.60x**) because the
  required robust/std ratios differ region-wise (J/psi 1.26, Z 0.88) while the model's
  delivered robust/std is ~0.78 (J/psi) - a tail-shape mismatch, not a scale problem.
* Consequence: no anchor functional can be "correct" while the target and the delivered
  statistic are expressed in different estimators. The Run J anchor failure is consistent with a
  target derivation in injected-sigma units with an A = 1.434 constant solved at the Upsilon
  point (it implies s ~ 0.76-0.81), checked against a delivered width readout in a different
  estimator; the anchor equilibrium 1.0585 was a compromise between the marginal pull and that
  target. Under the RMS convention the in-domain targets imply s = 0.75 (J/psi) / 0.79 (Z)
  (spread ~1.05x) and the Upsilon 1S target implies 1.08 (inconsistency ~1.35-1.40x), so the
  qualitative conclusion survives the correction; the numbers must be re-read under one
  declared convention before any width claim.""")

# --- Result 4: Upsilon selection disclosure + threshold correction
t = t.replace(
"""## Result 4 - shape families do not remove the conflict

Worst relative deviation over the three declared targets (measured decodes; a family is
"consistent" if it enters the pre-declared ±10 % band):""",
"""## Result 4 - shape families move the worst deviation to the ±10 % boundary, but the selection consumed the Upsilon target

**Correction (2026-10-19).** The family selection minimised the worst deviation over the three
targets **including Upsilon**, so these rows are **post-hoc development-calibrated**, not
independent holdout validation: the Upsilon target is consumed by the selection and the
subsequent "held-out" reading no longer applies to this section.

Worst relative deviation over the three declared targets (measured decodes; a family would be
"consistent" if it entered the pre-declared ±10 % band - see the threshold note below):""")

t = t.replace(
"| low-pT log slope (a + c·log(pT/5)) | 2 | a=0.97, c=−0.10 | **10.0 %** | +3.7 % | −0.8 % | −10.0 % |",
"| low-pT log slope (a + c·log(pT/5)) | 2 | a=0.97, c=−0.10 | **9.97 %** (inside ±10 % by 0.03 pp, boundary) | +3.7 % | −0.8 % | −10.0 % |")

t = t.replace(
"""* a single scale's best three-target compromise is **13.7 %** (J/psi and Z slightly wide,
  Upsilon 12 % narrow); a low-pT slope improves it to 10.0 %. Nothing gets inside ±10 %.""",
"""* a single scale's best three-target compromise is **13.7 %** (J/psi and Z slightly wide,
  Upsilon 12 % narrow); the low-pT log-slope family reaches **9.97 %**, which is numerically
  inside the pre-declared ±10 % band by 0.03 percentage points. It is a boundary value and it
  was selected on the Upsilon deviation itself, so it is **not an independent pass**: it needs
  confirmation with the target excluded from selection (or a pre-registered re-run). The other
  families remain outside the band (12.9-14.1 %).""")

# --- Result 5: estimator labelling
t = t.replace("| J/psi | 1.017 | 0.982 | 0.882 | 17.37 MeV | 0.28 MeV |\n| Z | 0.600 (grid edge) | 0.600 (grid edge) | 0.840 | 760 MeV | 55 MeV |",
"| J/psi | 1.017 | 0.982 | 0.882 (mean-std) / 0.751 (RMS) | 17.37 MeV | 0.28 MeV |\n| Z | 0.600 (grid edge) | 0.600 (grid edge) | 0.840 (mean-std) / 0.790 (RMS) | 760 MeV | 55 MeV |")
t = t.replace(
"""The marginal prefers ~15-20 % *wider* than the in-domain target for J/psi and runs to the grid
edge for Z: the marginal distance is dominated by genuine prior-vs-data shape differences
(continuum, background, the Z line shape), not by the width. This is the same effect that made
the joint training's marginal width term inert (Q7): **the width is not identifiable from the
CMS marginal at the precision needed**, so the marginal cannot be used to "learn" the scale.""",
"""The marginal W1 minimum sits at s ~ 1.0 for J/psi while the in-domain width targets imply
0.75-0.90 depending on the estimator convention (10-35 % wider), and it runs to the grid edge
for Z: the marginal distance is dominated by genuine prior-vs-data shape differences (continuum,
background, the Z line shape), not by the width. This is the same effect that made the joint
training's marginal width term inert (Q7): **the width is not identifiable from the CMS
marginal at the precision needed**, so the marginal cannot be used to "learn" the scale.""")

# --- Verdict corrections
t = t.replace(
"""2. **But the full declared target set is not satisfiable**: Upsilon 1S wants a 1.20-1.26×
   larger amplitude than J/psi+Z; single-scale best compromise 13.7 %, best small shape family
   10.0 %, free per-eta/pT factors still leave the 1S 29 % low. No "corrected anchor functional"
   can change this arithmetic - it is a property of the frozen kernel law versus the declared
   targets.""",
"""2. **But the full declared target set is not satisfiable** with one scale: Upsilon 1S wants a
   1.20-1.26x larger amplitude than J/psi+Z; single-scale best compromise 13.7 %, the low-pT
   slope reaches a 9.97 % boundary value only when selected on the Upsilon target itself
   (post-hoc, not an independent pass), and free per-eta/pT factors fitted on the in-domain pair
   still leave the 1S 29 % low. No "corrected anchor functional" can change this arithmetic -
   it is a property of the frozen kernel law versus the declared targets.""")
t = t.replace(
"""3. **The current target bookkeeping is not self-consistent in estimator terms** (marginal
   variance vs mean sample std vs robust half-width vs fitted peak), which is the clean
   explanation of the Run J anchor failure and must be fixed before any width claim.""",
"""3. **The width estimators themselves disagree by up to 1.65x** (mean-std vs RMS vs robust vs
   fitted peak). The scoring script is RMS-consistent; the mismatch appeared in the analysis
   scripts, which compared mean-std to a variance-derived target. This must be fixed (one
   declared canonical estimator) before any width claim, and it is consistent with the Run J
   anchor failure.""")
t = t.replace("| 2 | a=1.05, b=−0.36 | **12.9 %**", "| 2 | a=1.05, b=−0.36 | 12.9 %")
t = t.replace(
"   or (iii) a **declared shape calibration with a low-pT pT-law term** (the only family that\n   showed two-digit-but-not-in-band improvement), with the information budget stated and the\n   Upsilon OOS claim replaced.",
"   or (iii) a **declared shape calibration with a low-pT pT-law term** (the only family that\n   reached the ±10 % boundary, 9.97 %, post-hoc), with the information budget stated and the\n   Upsilon OOS claim replaced.")

# --- Add corrections/limitations appendix at end
t = t.rstrip() + """

## Corrections and evidence limits (2026-10-19)

1. The scorecard's `within_std_rms_gev` is a proper RMS (variance-consistent); the estimator
   mixing was in the ladder/scan analysis scripts, not in the scoring code (see Result 2).
2. The shape-family scan selected on the Upsilon deviation itself, so Result 4 is post-hoc
   development-calibrated, not independent holdout; the 9.97 % point is inside ±10 % only at the
   boundary and needs independent confirmation.
3. H1/H2-style evidence in this line is bench-only; the ladder/scan use 2000-4000 fixed-z events
   and one ensemble, and the CMS marginal scan is a diagnostic rather than a validation.
4. The in-domain/Upsilon conflict persists under the RMS convention (1.35-1.40x) but the exact
   numbers quoted in Results 2-4 were computed in the mean-std convention and must be re-derived
   under the single declared convention before being quoted in a paper.
"""
p.write_text(t, encoding="utf-8")
print("structured_width_target doc corrected")
