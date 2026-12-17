from pathlib import Path
p = Path("memory.md")
t = p.read_text(encoding="utf-8")
section = """

### 2026-10-18 (evening) — plan (a): is a self-consistent CMS width target feasible? The blocker is estimator bookkeeping; the Upsilon 1S vs in-domain conflict is 1.20-1.26x (section 1.76)

**artifact-measured on the structural response; no training involved. New files:
`scripts_joint/structured_width_ladder.py`, `scripts_joint/structured_shape_scan.py`,
`outputs/cms_Joint/structured_width_ladder{,_prior}/{results.json,RESULTS.md}`,
`outputs/cms_Joint/structured_shape_scan/{results.json,RESULTS.md}`,
figures `fig10_structured_width_ladder.png`, `fig11_structured_shape_scan.png`;
record `docs/structured_width_target_2026-10-18.md`. Suite still 835 OK / 2 skipped.**

This is the direct follow-up of §1.75: after the Run J arms failed to beat the frozen declared
calibration, the user asked whether the two escape routes had been explored. (b) (real
CMS-simulation pairs) was only environment-checked - no CMSSW, no CMS sim files on disk. (a) (a
self-consistent width target) is what this section does, using the fact that the structured
decoder is fully structural, so its delivered width at any scale is exactly measurable
without training.

**Ladder (`structured_width_ladder.py`).** s in {0.6..1.3}, 2000 fixed-z events x 32 draws,
two z ensembles (cached training z_test = "filtered"; raw-prior = scorecard convention),
three estimators, held-out Upsilon 1S read with the project's 1.69 fitter.
- Delivered width is EXACTLY linear in s (K mean-std 26.999 MeV J/psi, 3439.2 MeV Z; rel. rms
  residual 0.03%/0.23%). Implied scale is scale-independent - the structural channel is
  identifiable in its one parameter.
- **The target bookkeeping mixes width estimators.** At s=1.0 the same deliverd response
  implies s = 0.882 (J/psi, mean per-event std), 0.751 (J/psi, sqrt of mean per-event variance
  = the marginal-variance-excess convention the `required_std` was derived in), 1.282 (J/psi,
  robust half-width); Z: 0.840 / 0.790 / 0.803. The scorecard's delivered `within_std_rms_gev`
  is actually a mean-of-stds while `required_std_gev` is a variance excess (Jensen gap), and
  the robust convention differs region-wise (spread 1.60x; the model's delivered robust/std is
  0.78 for J/psi vs the required 1.26 - a tail-shape mismatch). **No anchor can be "correct"
  while stated in different estimators.**
- **In-domain pair is consistent, the held-out Upsilon is not.** Mean-std convention: implied s
  J/psi 0.882, Z 0.840 (filtered; spread 1.051x), best single s = 0.8607 (worst deviation 2.5%);
  raw-prior ensemble: 0.903/0.902 (spread 1.0005x), best 0.9026 (0.03%). Held-out Upsilon 1S
  implies s = **1.082**; at the in-domain best scale it reads **0.794x CMS** (filtered) /
  **0.832x** (prior) -> **inconsistency factor 1.257x / 1.199x**. In the variance convention the
  best in-domain scale is 0.75-0.79 and the inconsistency 1.35-1.40x. So a self-consistent
  single-scale target EXISTS for the in-domain pair, but the declared three-target set cannot
  be satisfied by one scale: s=1.10 (1S = 0.995-1.007) leaves in-domain widths +25-31% high.
- **Shape families do not remove it.** Measured worst deviation over the three targets:
  uniform 1 number 13.7%; eta polynomial 2 numbers 12.9%; low-pT log slope 2 numbers **10.0%**
  (J/psi +3.7, Z -0.8, 1S -10.0); 3-number combination 14.1% (grid-limited); free per-|eta|
  factors fitted only to the in-domain pair still leave the 1S **-28.9%**. The eta/pT shape
  cannot separate Upsilon kinematics (muon pT ~4.6) from J/psi (~7) without changing the
  kernel's low-pT pT law.
- **The CMS marginal is a biased width estimator.** W1(decoded, CMS x) vs s: J/psi minimum at
  s=1.017 (in-domain target 0.86-0.90 -> ~15% high); Z monotone to the grid edge (min at 0.6)
  and the decoded Z marginal is worse than identity for s>=0.7. So the marginal distance is
  dominated by prior-vs-data shape differences and cannot calibrate the width - the same effect
  that made Q7's marginal width term inert.
- **Anchor failure now explained:** the `width_anchor.py` target (A=1.434 x within_std / mass
  in injected-sigma units) implies s~0.76-0.81, while the delivered-width target implies
  0.86-0.90 (mean-std) or 0.75-0.79 (variance) - the anchor's equilibrium 1.0585 was a
  compromise with a target in the wrong units. A corrected anchor is equivalent to a tether on
  s; since the decoder is structural, freezing s is equivalent -> no learning gain.

**Verdict on (a):** a self-consistent single-scale target is constructible (in-domain, in one
fixed estimator), but the full declared three-target set is not satisfiable by one scale or a
small shape family (best ~10% worst, outside the pre-declared +/-10% band). **The width is a
declared calibration, not a learnable quantity with the current objectives.** Clean options:
(i) in-domain calibration (s~0.77-0.90 depending on estimator) -> Upsilon OOS reads 0.79-0.83,
losing the current headline; (ii) keep s=1.10 -> in-domain +25-31% high; (iii) change the
kernel's low-pT pT law (a declared shape-model change, then recalibrate); or (iv) real
CMS-simulation pairs (~1000) for an independent conditional width. **First fix the estimator
bookkeeping** (make `required_*` and the delivered readout use the same estimator) before any
width claim.

**Still open.** (1) An estimator-consistent re-derivation of the required widths (which
estimator should be canonical: variance convention is defensible for `sqrt(var_x - var_z)`).
(2) Whether a declared low-pT pT-law term can reach the +/-10% band for all three targets with
a defensible information budget (the `pt_log` family reached 10.0%; a 3-4 parameter version was
grid-limited and needs a proper optimisation). (3) Real CMS-sim pairs. (4) Any resulting
declared calibration needs a 5-seed trained-arm replication before a main claim.
"""
if "section 1.76" not in t:
    t = t.rstrip() + section
    p.write_text(t, encoding="utf-8")
    print("appended 1.76")
else:
    print("already present")

# pointer update
t = p.read_text(encoding="utf-8")
old = "> **Current pointer (2026-10-18):** see **§1.75 at the end of this file**"
if old in t:
    t = t.replace(old, "> **Current pointer (2026-10-18 evening):** see **§1.76 at the end of this file** — plan (a) feasibility: the\n> width is a declared calibration choice; the target bookkeeping mixes estimators; the held-out\n> Upsilon 1S conflicts with the in-domain pair by 1.20-1.26x; the CMS marginal cannot identify the\n> width. §1.75 (A->B->C execution) and §1.74 (known-K programme) remain current context.")
    p.write_text(t, encoding="utf-8")
    print("pointer updated")
