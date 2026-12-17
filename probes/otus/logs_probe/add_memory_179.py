from pathlib import Path
p = Path("memory.md")
t = p.read_text(encoding="utf-8")
section = """

### 2026-10-19 (corrigendum) - corrections to sections 1.76-1.78 and the corrected project status (section 1.79)

The user checked the code, the raw results and the training records and found five
interpretation errors in the latest records. They are corrected here (sections 1.76-1.78 are left
as written; read them together with this corrigendum). Evidence labels below are source-verified
(code) or artifact-measured (results.json), as noted.

1. **The scorecard's width statistic is correct RMS, not mean-of-stds.** Section 1.76 claimed
   the response scorecard's delivered `within_std_rms_gev` was a mean of per-event sample stds
   and that the project mixed estimators inside the scoring script. Wrong (source-verified):
   `scripts_joint/response_scorecard.py` line 296 computes
   `sigma_only = sqrt(max(within_variance_mean_gev2, 0))`, and
   `fixed_z_noise_budget.py` computes `sigma_noise_only = sqrt(max(sigma_native^2 - sigma_zero^2, 0))`
   - the scoring script is variance-consistent RMS. The mixing was introduced by the later
   **analysis scripts** (`structured_width_ladder.py`, `structured_shape_scan.py`), which use
   `within_std_mean_gev` (mean of per-event stds) and compare it to `required_std` (a
   variance-derived quantity). The estimator sensitivity is real (the four estimators imply
   amplitudes differing by up to 1.65x), but its location is the analysis layer, not the scoring
   script. Consequence: the (a) numbers in section 1.76 were computed in the mean-std convention
   and must be re-read under the RMS convention before being quoted; under RMS, the in-domain
   targets imply s = 0.75 (J/psi) / 0.79 (Z) (spread ~1.05x) and Upsilon 1S implies 1.08
   (inconsistency ~1.35-1.40x), so the qualitative conclusion survives but the numbers change.
2. **The shape-scan threshold conclusion was written backwards.** Section 1.76 said "nothing
   gets inside +/-10%". Artifact-measured: the best point of `pt_log_2` has verified worst
   deviation **9.9697%**, numerically inside the pre-declared +/-10% band by 0.03 percentage
   points. It is a boundary value; the other families are 12.9-14.1%. But it is not an
   independent pass (next item).
3. **Upsilon is no longer an independent holdout in the shape scan.** The family scan's
   selection minimised the worst deviation over all three targets **including Upsilon**, so the
   Result-4 rows are **post-hoc development-calibrated**, not out-of-sample validation. The
   Upsilon-independent status applies only where Upsilon was used in no fit and no selection
   (e.g. the Run J frozen-reference readout). Any further "held-out Upsilon" claim must exclude
   it from selection.
4. **H1's improvement ratio wording.** H1's distribution-level W1 ratios to the paired identity
   are 0.513 / 0.330 / 0.638 -> the improvement is **36-67%** and the remaining W1 is **33-64%**
   of the paired-identity value. Do not write "headroom" without stating the reference; do not
   report the improvement as if it were the residual.
5. **Evidence limits beyond what was claimed.** H1 and H2 use only two seeds (0,1) and are
   bench-only (Delphes known-K); H2 validates a **simplified OTUS-style network** (shared
   3-layer MLP, 128 hidden, mean + log-width heads), not the project's 4x256 joint decoder; H1's
   distribution arm is a Richardson-Lucy prototype with a replay-measured kernel, **not a
   trained distribution-level encoder** (that training is still pending); the amortised
   posterior is not certified (pull-std instability). The H2 "restorable OTUS decoder" statement
   is therefore exploratory and needs confirmation with the real decoder architecture.

**Corrected status (supersedes the status sentences in 1.75-1.78).** Established:
a known-response benchmark and identifiability framework; a structured/declared response
calibration that delivers the CMS declared width (1S/CMS 0.995-1.007); a distribution-level
unfolding prototype (CMS mass W1 to 44%/77% of identity) and a validation protocol; and
exploratory bench evidence on task ceilings and on minimal paired calibration. Still open:
(i) the statistical convention (which single width estimator is canonical; re-derive all
numbers under it); (ii) independent validation (Upsilon must be excluded from selection;
5-seed replication for any main claim); (iii) posterior stability (fix or drop the amortised
posterior from the claims); (iv) real CMS paired data (none exists; the bench surrogate cannot
set the CMS amplitude); (v) the distribution-level encoder is not yet trained.
Next order: **unify the measurement convention -> decide the calibration choice -> repeat the
experiments under the unified convention**, before any further claim consolidation.
"""
if "section 1.79" not in t:
    t = t.rstrip() + section
    p.write_text(t, encoding="utf-8")
    print("appended 1.79")
else:
    print("already present")

# pointer: replace the current pointer paragraph
start = t.find("> **Current pointer (2026-10-19, latest):**")
if start != -1:
    end = t.find("\n\n", start)
    new_pointer = (
        "> **Current pointer (2026-10-19, corrected):** read **section 1.79 at the end of this file** "
        "as a corrigendum to sections 1.76-1.78: the scorecard is RMS-consistent (the estimator "
        "mixing was in the later analysis scripts); the shape-scan best point is 9.97% (numerically "
        "inside +/-10% but boundary and post-hoc, because Upsilon was used in the selection); H1's "
        "distribution improvement is 36-67% with 33-64% remaining; H1/H2 are two-seed simplified "
        "bench evidence and the distribution-level encoder is not yet trained. Corrected status: "
        "response baseline, structured calibration, unfolding prototype and validation protocol "
        "established; statistical convention, independent validation, posterior stability and real "
        "CMS paired data still open. Section 1.78 keeps the Method innovation inventory and the "
        "P0-P3 next-step plan; the first P0 item is now unify the measurement convention."
    )
    t = t[:start] + new_pointer + t[end:]
    p.write_text(t, encoding="utf-8")
    print("pointer updated")
else:
    print("pointer not found")
