from pathlib import Path
p = Path("memory.md")
t = p.read_text(encoding="utf-8")
section = """

### 2026-10-19 (later still) - assumption ledger: the rest of the balance (section 1.83)

**proposal / source-verified / artifact-measured.** The pT-law failure (1.82) is one instance of a
general risk: many fixed references can move results. A full ledger is written in
`docs/assumption_ledger_2026-10-19.md` with status labels, the validation test, and the cost of
each. Summary:

Tier 1 - response shape (directly set the widths):
- R1 pT law: **falsified (open)**, fix = in-loop fit to retained cells (1 day).
- R2 |eta| dependence (6 bins): **unvalidated (partially falsified)** - low-pT cell ratios still
  vary 0.62-0.74 across eta rows; fit jointly with R1.
- R3 knee position 20 GeV: **unvalidated** - fit as a free parameter in the same fit.
- R4 tail ratio 0.25 Student-t(4): **unvalidated, suspect** - the config itself says the tail is
  "inherited and untested against the peak shape"; artifact-measured inconsistency at s*: J/psi
  canonical 1.035 vs trimmed 0.877 vs robust 0.584 (Z: 0.964/0.928/0.913), i.e. the delivered
  J/psi tails are too heavy for its central width; test against peak sidebands and fit the tail.
- R5 sigma_cap 0.25, R6 pt_max 200: unvalidated but cheap sensitivities; R7 two-flow-step
  composition is a documented structural choice (the law fit must include it).
Tier 2 - data/prior/estimator:
- D1 **identity mean map** (E[x|z]=z; no momentum scale/bias/angular smearing): **unvalidated,
  material** - the mean head is stripped; test peak positions/scale in eta/pT. This is the next big
  hidden assumption after the pT law.
- D2 required_std prior fidelity (MG5+Pythia8 tune/PDF/EW, prior pT spectrum): unvalidated; test by
  reweighting/prior variants (Upsilon has two priors).
- D3 J/psi continuum background in the required width: unvalidated (slice required 18.6 vs pooled
  23.8 MeV shows composition effects); sideband correction needed.
- D4 Z-window DY background: small, unvalidated.
- D5 Upsilon 1S fitter: validated only with ~2% bin quantization; use full seed_readout for the
  paper number.
- D6 canonical estimator: validated/decided. D7 grouped splits: validated (manifest+tests).
- D8 seed determinism: H1 hash bug found and fixed; other scripts not audited (3 hours).
Tier 3 - historical/selection: H1 Upsilon used to choose 1.10; H2 Upsilon in shape-scan selection;
H3 1.10 falsified by the new convention; H4 posterior (pull std 1.05-1.64) - documented/open, do not
quote as a claim.

**Acceptance for "the balance is level" before the next confirmatory experiment:** Tier-1
references validated (flat cell residuals, chi2/dof ~ 1 after R1/R2/R3 fit; R4 tail measured or
banded), D1/D2 quantified bands, D3/D4 background corrections applied, D8 audit done, Upsilon
claims labelled correctly, posterior out of claims. Only then recalibrate plan-A s* and re-read
Upsilon with the assumption band as the systematic error.

**Order (W1 balance pass):** (1) R1/R2/R3 in-loop law fit to the retained cells, J/psi+Z jointly
(~1 day); (2) R4/R5/R6 tail + cap tests (~1 day); (3) D1 mean-map bias test (~1 day); (4) D2 prior
reweight + D3/D4 sideband corrections (~2 days); (5) recalibrate s*, re-read Upsilon, write the
systematic band (~1 day).
"""
if "section 1.83" not in t:
    t = t.rstrip() + section
    p.write_text(t, encoding="utf-8")
    print("appended 1.83")
else:
    print("already present")
start = t.find("> **Current pointer (2026-10-19, latest):**")
if start != -1:
    end = t.find("\n\n", start)
    new_pointer = (
        "> **Current pointer (2026-10-19, final):** the balance is being audited. Read **section "
        "1.83 (assumption ledger, `docs/assumption_ledger_2026-10-19.md`)** and 1.82 (the pT law was "
        "falsified by the data cell test). Before any further experiment: R1/R2/R3 in-loop corrected "
        "law fit, R4 tail-ratio sideband test, D1 mean-map bias test, D2/D3/D4 prior+background "
        "systematics, D8 seed audit; then recalibrate s* and re-read Upsilon with the assumption "
        "band. Sections 1.81 (plan-A under the old law), 1.80 (canonical estimator), 1.79 (audit "
        "corrigendum) are required context."
    )
    t = t[:start] + new_pointer + t[end:]
    p.write_text(t, encoding="utf-8")
    print("pointer updated")
