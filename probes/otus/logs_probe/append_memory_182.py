from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/width_estimator_decision_2026-10-19.md")
t = p.read_text(encoding="utf-8")
addendum = """

## 9. Addendum (2026-10-19, W1): the declared pT law fails its data validation

The plan-A row tables above are *conditional on the declared pT law*
`sigma_logpT = scale*(offset(eta)+slope(eta)*max(0,pT-20 GeV))`. A matched-estimator cell test
against the retained data-driven per-cell resolution measurements
(`docs/kernel_pt_law_validation_2026-10-19.md`) **falsifies that law's pT dependence**: the
model/data resolution ratio rises with pT from 0.62-0.74 at low pT to 1.67-2.01 at high pT for
J/psi (+1.76 %/GeV, 24 sigma, chi2/dof 44) and from 0.72-0.84 to 1.52-1.74 for Z (+6.99 %/GeV,
38 sigma, chi2/dof 59). The data resolution is nearly pT-independent in the probed range (Z
improves with pT), while the declared law keeps growing above the knee.

Consequences: s* = 0.740588 and the Upsilon 1S prediction 0.6693 are **law-dependent**; a flatter
corrected law moves the compromise (the trimmed-score sensitivity already pointed to s* ~0.80-0.84).
Until the corrected law fit (candidates A/B/C in the validation note) and the re-calibration are
done, the plan-A width numbers must be quoted **with this law caveat**, and the pT law must not be
presented in the paper as validated. The two-region, two-estimator consistency makes the
qualitative rejection robust; the exact corrected law is the next W1 deliverable.
"""
if "Addendum (2026-10-19, W1)" not in t:
    t = t.rstrip() + addendum
    p.write_text(t, encoding="utf-8")
    print("decision doc addendum added")
else:
    print("already present")

p = Path("memory.md")
t = p.read_text(encoding="utf-8")
section = """

### 2026-10-19 (late) - the declared pT resolution law FAILS its data validation (section 1.82)

**artifact-measured.** W1 validation of the kernel's declared pT law
(`sigma_logpT = scale*(offset(eta)+slope(eta)*max(0,pT-20 GeV))`, plan-A kernel) against the
retained data-driven per-cell resolution measurements (`resolution_kernel` provenance.cell_table),
with a matched robust-width estimator on both sides (model cells decoded with the plan-A kernel,
same quadrature convention):
- **J/psi**: model/data resolution ratio 0.62-0.74 at low pT (mean 6-15 GeV) -> 1.67-2.01 at high
  pT (mean ~25 GeV); all-cell slope **+1.76 %/GeV (24 sigma)**, chi2/dof 44 (23 cells); per-eta
  rows all positive at 6-12 sigma.
- **Z** (cleaner): 0.72-0.84 at mean pT 33-37 GeV -> 1.52-1.74 at mean pT 45-46 GeV; slope
  **+6.99 %/GeV (38 sigma)**, chi2/dof 59 (10 cells).
- Secondary canonical variance slices independently show the same sign (J/psi normalised ratio
  0.66-0.75 -> 1.70-2.17; Z 0.31-0.52 -> 1.39-1.69), although that estimator is outlier-sensitive.
- The data resolution is nearly pT-independent in the probed range (Z even improves with pT:
  ~3.4 GeV at mean 37 GeV -> ~1.85 GeV at mean 45 GeV), while the declared law keeps growing above
  the knee: the model is ~30% too narrow at low pT and 70-100% too wide at high pT.

**Consequence: the declared pT law is falsified at the level the paper needs.** Plan A's
s* = 0.740588 and the Upsilon 1S prediction 0.6693 are *law-dependent* (the pooled calibration
averages the low-pT narrow / high-pT wide error); a flatter corrected law will move them (trimmed
sensitivity already pointed to s* ~0.80-0.84). This is the concrete origin of the W1 tail
systematic. Do not present the current pT law as validated, and quote the A width numbers with the
law caveat. Doc: `docs/kernel_pt_law_validation_2026-10-19.md`; script
`scripts_joint/kernel_pt_law_validation.py`; figure
`outputs/cms_Joint/kernel_pt_law_validation/fig14_kernel_pt_law_validation.png`.

**Next (W1 continuation):** fit a corrected pT law to the same cells with the model composition in
the loop, candidates (A) flatter per-eta slope, (B) saturating exponential above the knee,
(C) linear-to-pT_flat then plateau; acceptance = flat model/data ratio in pT (chi2/dof ~ 1, slope
consistent with zero); then recalibrate s* with the canonical estimator and redo the Upsilon OOS
readout; record the s* band across candidate laws as the W1 systematic. The historical cell data
were used to build earlier kernel candidates, so the *trend* (not absolute normalisation) is the
validation statement.
"""
if "section 1.82" not in t:
    t = t.rstrip() + section
    p.write_text(t, encoding="utf-8")
    print("appended 1.82")
else:
    print("already present")
start = t.find("> **Current pointer (2026-10-19, final):**")
if start != -1:
    end = t.find("\n\n", start)
    new_pointer = (
        "> **Current pointer (2026-10-19, latest):** see **section 1.82 at the end of this file** - "
        "the declared pT resolution law FAILED its data validation (model/data resolution ratio "
        "rises with pT: J/psi 0.62-0.74 -> 1.67-2.01, +1.76 %/GeV 24 sigma; Z 0.72-0.84 -> 1.52-1.74, "
        "+6.99 %/GeV 38 sigma). Plan A's s*=0.740588 and Upsilon 1S 0.6693 are law-dependent and "
        "must be quoted with that caveat; the corrected-law fit + recalibration is the next W1 step. "
        "Sections 1.81 (plan-A confirmation under the old law), 1.80 (canonical estimator), 1.79 "
        "(audit corrigendum) remain required context."
    )
    t = t[:start] + new_pointer + t[end:]
    p.write_text(t, encoding="utf-8")
    print("pointer updated")
