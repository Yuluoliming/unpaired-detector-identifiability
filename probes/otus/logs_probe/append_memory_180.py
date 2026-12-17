from pathlib import Path
p = Path("memory.md")
t = p.read_text(encoding="utf-8")
section = """

### 2026-10-19 (later) - canonical width estimator decided; plan A pre-registered (section 1.80)

User decision: **plan A** (in-domain amplitude calibration on J/psi+Z, Upsilon 1S out of sample).
This section fixes the canonical estimator and the plan-A calibration point. Full record:
`docs/width_estimator_decision_2026-10-19.md`; script
`scripts_joint/width_estimator_decision.py`; config `configs_joint/cms_Joint_Run_A_inDomainCalib.yaml`;
the scorecard now emits the canonical ratio `sigma_noise_only_over_required`.

**Decision.**
- Canonical estimator = **variance-consistent conditional RMS**: delivered =
  sqrt(mean per-event decode variance) = scorecard `sigma_noise_only`/`within_variance_mean_gev2`;
  target = `required_std` = sqrt(var(x_split) - var(z_split)). Same functional form on both sides
  (law of total variance), so this is the only definition-consistent pair.
- Ensemble = **full cached split** (fixed draws 32, fixed seed); calibration on split-1, assessment
  on split-2; Upsilon read only after the amplitude is frozen.
- Finite-sample discipline: bootstrap CI over events + trimmed RMS (top 1% per-event variance
  dropped) + per-event variance quantiles; tail systematic quoted separately from the CI.
- Secondary only: robust half-width ratio. Diagnostic only: mean per-event std (Jensen-suppressed;
  never compare to required_std - that was the earlier analysis-layer error).
- OOS: Upsilon 1S fitted peak sigma; the structured kernel shape was fitted on J/psi+Z only, so
  the plan-A amplitude calibration leaves Upsilon genuinely out of sample.

**Evidence (artifact-measured; structural response, no training).** Required widths recomputed from
the cached splits match the documented constants exactly (test J/psi 23.815 MeV, Z 2884.00 MeV).
Estimator comparison at s=1.0 (test): implied scale J/psi/Z = 0.714/0.766 (RMS, spread 1.073x),
0.855/0.821 (mean-std, 1.042x), 1.269/0.811 (robust, 1.565x); the RMS is canonical by functional
consistency, not by spread.
Plan-A calibration (split-1): implied scales J/psi 0.7218, Z 0.7599; rule = geometric mean ->
**s* = 0.740588** (per-scale range 0.7386-0.7418; bootstrap-geomean CI ~0.731-0.747).
Assessment (split-2, canonical): **J/psi 1.0345 [1.0188,1.0539], Z 0.9631 [0.9585,0.9673]** -> both
inside the pre-declared +/-10% band (worst 3.7%). Reference: at s=1.0 the canonical ratios are
1.4005 (J/psi) / 1.3057 (Z); at the old declared 1.10 they are 1.542 / 1.439 (i.e. under the
canonical convention the old declaration is much too wide in-domain).
**Upsilon 1S out of sample at s*: 0.6693 x CMS (56.5 MeV)** (grid: s=0.75 0.669, s=0.80 0.723,
s=1.00 0.888, s=1.10 0.977). Plan A's predicted headline: in-domain calibration works, Upsilon is
under-predicted by ~33% - the honest OOS failure that localises the missing shape degree of freedom.
**Tail systematic:** the RMS is variance-dominated by high-variance events (J/psi per-event variance
q50/q90/q99/max = 6.3e-4/1.1e-3/1.1e-2/0.504; Z = 11.0/25.1/62.7/618.3); dropping the top 1% moves
the canonical ratio by -15.7 pp (J/psi) / -3.6 pp (Z) at s*. A tail-consistent calibration (if the
high-pT kernel law were corrected) would give s* ~0.80-0.84 and Upsilon ~0.72-0.76 (still 24-28%
narrow). Plan A must report the canonical number AND this tail sensitivity.

**Plan-A pre-registration (frozen before trained-arm runs).** s* = 0.740588 pinned to a 2e-6 band in
the A config; encoder-only training (the decoder is structural - the width claim does not depend on
training); acceptance: canonical ratio inside [0.9,1.1] on split-2 for BOTH J/psi and Z with
bootstrap CI and tail sensitivity reported; Upsilon 1S read after freeze; 5-seed replication applies
to encoder/marginal claims only (a trained checkpoint cannot change the structural width); no
Upsilon/split-2/robust-ratio value in the calibration.

**Next steps.** (1) run the A trained arm (artifact + checkpoint; width numbers already fixed by the
structural response) and add a canonical readout helper for run dirs; (2) high-pT kernel-law / tail
systematic study (precursor of plan C; the tail dominates the canonical variance); (3) A's paper
section: in-domain calibration + Upsilon OOS failure + tail budget; (4) 5-seed only for encoder-side
claims; (5) continue refitting the remaining numbers (ladder/shape-scan) under the canonical RMS
convention before any paper table.
"""
if "section 1.80" not in t:
    t = t.rstrip() + section
    p.write_text(t, encoding="utf-8")
    print("appended 1.80")
else:
    print("already present")

start = t.find("> **Current audit pointer (2026-10-19")
if start != -1:
    end = t.find("\n\n", start)
    new_pointer = (
        "> **Current pointer (2026-10-19, latest):** see **section 1.80 at the end of this file** - "
        "canonical width estimator decided (variance-consistent conditional RMS; full cached splits; "
        "split-1 calibration / split-2 assessment; bootstrap + trimmed-tail sensitivity) and plan A "
        "pre-registered: s* = 0.740588, split-2 canonical ratios 1.0345 (J/psi) / 0.9631 (Z), "
        "Upsilon 1S OOS prediction 0.669 x CMS, tail systematic reported separately. Sections 1.79 "
        "(audit corrigendum) and 1.78 (Method inventory + earlier P0-P3 plan) remain required "
        "context; the earlier estimator-mixing wording in 1.76-1.78 is superseded by 1.79/1.80."
    )
    t = t[:start] + new_pointer + t[end:]
    p.write_text(t, encoding="utf-8")
    print("pointer updated")
else:
    print("pointer not found")
