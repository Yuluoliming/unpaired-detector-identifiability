from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/validation_protocol_2026-10-18.md")
t = p.read_text(encoding="utf-8")
anchor = "## 3. Primary endpoints, by claim"
section = """## 2.5 Canonical width estimator (decision 2026-10-19)

The project uses ONE canonical estimator for response-width claims (full record:
`docs/width_estimator_decision_2026-10-19.md`):

* **target**: `required_std = sqrt(var(x_split) - var(z_split))` (variance excess; law of total
  variance);
* **delivered**: `sqrt(mean per-event decode variance)` = the scorecard's `sigma_noise_only`
  (`within_variance_mean_gev2`); ratio field `sigma_noise_only_over_required`;
* **ensemble**: the full cached split (no 256-event raw-prior sample), fixed draws and seed; for a
  calibration, split-1 is used to fix the parameter and split-2 to assess;
* **finite-sample discipline**: bootstrap CI over events + trimmed RMS (top 1 % per-event variance
  dropped) as a sensitivity check + per-event variance quantiles; a single point value is not a
  result, and the tail systematic is quoted separately from the statistical CI;
* **secondary only**: robust half-width ratio (`within_robust_over_required`; its target is a
  quadrature heuristic, not a variance decomposition);
* **diagnostic only**: mean per-event std (Jensen-suppressed; never compare to `required_std`);
* **out-of-sample**: Upsilon 1S fitted peak sigma, read only after the response is frozen.

Every width claim in a paper must state which of these was used; mixing them (as the earlier
ladder/shape-scan analysis did) is a reporting error, not a result.

"""
assert anchor in t
t = t.replace(anchor, section + anchor, 1)
p.write_text(t, encoding="utf-8")
print("validation protocol patched")
