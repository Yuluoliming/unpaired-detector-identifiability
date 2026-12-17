from pathlib import Path
p = Path("memory.md")
t = p.read_text(encoding="utf-8")

section = """

### 2026-10-19 (later) - paired-data provenance/compliance, paper Method innovation inventory, and the next-step plan (section 1.78)

**A. Paired-data provenance and compliance (the user asked directly; keep this answer citable).**
The ~10^3 paired events used in the bench experiments (Q2/Q5/Q7/Q8/H2) come from the P1a
Delphes pilot `pilot_delphes/paired/delphes_pilot_pairs.h5`, a fully reproducible open-source
chain: the project's MG5+Pythia8 priors (`data/*.hdf5`, declared, sha256) -> Delphes 3.5.1 with
the pinned pilot card (card sha256 in RUN_MANIFEST) -> 64 independent detector draws per truth
event -> charge-exact + DeltaR<0.1 matching (keep status 0) -> grouped 70/10/20 splits by truth
`row_index`, with replica groups inheriting the split (`_assert_no_group_leakage` in
bench_common) -> training/calibration only on split-0, split-1 early stopping, split-2 final
read -> nested budget subsets fixed across seeds. Upsilon is a holdout only for the CMS model;
the bench may read it because the bench is the measuring instrument.
Compliance verdict: **compliant as T2 method-validation evidence** (known simulator, known
answer), **not** evidence about the CMS detector. "~10^3 pairs suffice" is a BENCH
information-budget estimate -> proposal/hypothesis for CMS (Delphes has a known K and fewer
nuisances; CMS has mean-map/tail/eta-pT systematics, so ~10^3 is a lower bound).
CMS side: CMS open data has no truth partner (`load_joint_regions` returns empty pair_indices
for the muon regions); no CMSSW and no CMS-sim/MiniAOD/GEN-SIM files were found on disk. The
only CMS-side pair file is the **DECLARED DELPHES SURROGATE**
`pilot_delphes/calibration/delphes_pairs_calib.h5` (seed 20261018; 3x2500 events; 4843 matched
train pairs; manifest sha256; h5 sha256 a9244a3f...): its absolute resolution is ~1.5x the
CMS-required amplitude (section 1.51). It was used for machinery/end-to-end demo only; its
paired run pulled the CMS structured scale to 0.9985 and the 1S to 0.918x CMS, i.e. it does NOT
reproduce the declared CMS calibration 1.10 -> empirical domain-boundary confirmation. It must
never set the CMS amplitude.
Rules to keep in the paper: separate T2 vs T3 claims; bench truth is simulator closure, not
independent data validation; never call the surrogate or bench pairs "CMS calibration data"; the
CMS width claim is a declared calibration (1.10) with data-side validation only.
A compliant CMS paired sample would need CMS GEN-SIM-RECO (CMSSW+GEANT4 production of our
MG5+Pythia8 events) or official CMS sim matched to our priors, or a data-driven pseudo-pair
method with its own identifiability analysis; scoped (no CMSSW installed) but not produced.

**B. Paper Method innovation inventory (claimable, with the evidence pointer).**
1. **Declared/structured response channel**: physics-kernel shape + a few calibrated amplitude
   numbers; strip-not-zero (unreachable parameters physically removed); parameter-activity
   contract; K constant once the shape is frozen (0.48-0.8% rms), so a one-parameter width
   calibration is well posed (bench anchor 0.997 [0.992,1.002] every seed without pairs; CMS
   frozen declared calibration 1S/CMS 0.995-1.007). Delta vs OTUS: an identifiability-controlled
   response parameterisation instead of free latent response channels.
2. **Identifiability-first validation framework**: known-K bench + identity/floor/gauge +
   permutation-invariance test + diagnostic-power map; evidence tiers T1/T2/T3, endpoint
   whitelist, blind-spot checklist, MDEs, per-claim reporting template
   (`docs/validation_protocol_2026-10-18.md`). Evidence: marginal metrics exactly
   permutation-invariant (max 2.0 sigma vs paired 1380-2970 sigma), visibility N~10^8, the
   per-event encoder metric rewards narrowing.
3. **Minimal paired-calibration recipe for unidentifiable response parameters**: full unpaired
   objective + paired lognormal NLL + declared-calibration init/reset; ~10^3 nested pairs;
   replicated across three random-init families (1.037/1.034/1.034); MSE does not identify
   sigma; multi-draw pairs and pairs-first are needed for a mean map (H2); the shuffled control
   explodes.
4. **Encoder task reframing**: the per-event inverse is at its identity ceiling (ratio
   1.003-1.032), and using it as a generator worsens the mass W1 (1.04-5.94x identity); only
   distribution-level deconvolution has headroom (36-67% of the paired-identity W1 on the bench;
   CMS RL prototype 44%/77% of identity). Delta: a task/metric definition instead of per-event
   resolution.
5. **Estimator-consistent target bookkeeping**: four width estimators imply amplitudes differing
   by up to 1.65x; the declared three-target set cannot be met by one scale (inconsistency
   1.20-1.26x; small shape families best ~10% worst deviation; the CMS marginal is a biased
   width estimator). Delta: a precise negative result plus the rule (fix one estimator; the
   width is a declared calibration, not learnable with the current objectives).
Non-claims: OTUS architecture, sliced-Wasserstein, flow networks, Richardson-Lucy,
Delphes/MG5/Pythia and CMS data are not ours.

**C. Next steps (ordered; labels are proposals unless marked otherwise).**
P0 (paper-blocking):
1. Declare the canonical width estimator and re-derive the required widths in the same
   convention (the variance convention is defensible for required_std = sqrt(var_x - var_z));
   rebuild the Run J readout under it. (proposal; evidence section 1.76)
2. Decide and pre-declare the calibration choice: (i) in-domain calibration s ~ 0.77-0.90
   (Upsilon OOS then reads 0.79-0.83), or (ii) keep the declared 1.10 (in-domain +25-31% in the
   mean-std convention), or (iii) change the kernel low-pT pT law as a declared shape
   calibration. All three cannot hold. (evidence section 1.76)
3. 5-seed replication of any Run J arm that becomes a main claim (section 1.74 rule).
4. Fix or retire the amortised posterior: the H1 pull-std instability (a collapsed coordinate)
   must be fixed before the posterior is a product; otherwise report coverage only.
P1 (architecture/method):
5. Distribution-level encoder: train an amortised deconvolution/posterior objective on the bench
   (target the H1 headroom 36-67%), then on CMS; validate with W1/coverage and
   identity/paired-identity references. This is the natural next architecture experiment
   (section 1.77 open item d).
6. Mean-map identifiability: pairs-first training, multi-draw K > 8, and/or tether the mean map
   to the declared response; test whether the trunk can be restored without the transport-map
   solution (H2 open item b).
7. If the anchor route is chosen: implement the delivered-width anchor (single estimator,
   explicit per-region targets) config-gated, and pre-declare the read.
P2 (data):
8. CMS-simulation paired sample: scope a CMSSW GEN-SIM-RECO production (or find official CMS sim
   matched to our priors), cost the campaign; decision point - without it the CMS width stays
   declared (sections 1.75-1.77).
9. Optional intermediate: CMS-resolution-tuned Delphes surrogate (still declared, weaker claim);
   document that it cannot set the CMS amplitude.
P3 (paper/writing):
10. Method section skeleton: declared response channel; identifiability protocol; calibration
    recipe; task/metric definitions; estimator bookkeeping; CMS application + evidence tiers.
    Append the validation protocol as an appendix; figures fig1-fig13.
11. Reconstruct the committed-artifact list / data-availability statement (scripts + RESULTS.md
    + figures + run dirs on disk; the .h5 files are untracked with sha256 in the READMEs).

**Open risks**: the Upsilon OOS vs in-domain trade-off; the robust-convention tail mismatch
(needs a tail-shape parameter to be reconciled); the declared 1.10 versus the CMS in-domain
widths; no compliant CMS paired sample.
"""
if "section 1.78" not in t:
    t = t.rstrip() + section
    p.write_text(t, encoding="utf-8")
    print("appended 1.78")
else:
    print("already present")

# replace the pointer paragraph
start = t.find("> **Current pointer (2026-10-19):**")
if start != -1:
    end = t.find("\n\n", start)
    new_pointer = (
        "> **Current pointer (2026-10-19, latest):** see **section 1.78 at the end of this file** - "
        "paired-data provenance/compliance (bench ~10^3 pairs: T2 only, Delphes pilot; no compliant "
        "CMS paired sample exists and the Delphes surrogate must never set the CMS amplitude), the "
        "paper Method innovation inventory (declared response channel; identifiability-first "
        "validation framework; minimal paired-calibration recipe; encoder task reframing; "
        "estimator-consistent target bookkeeping), and the ordered next-step plan P0-P3 (estimator "
        "decision -> calibration choice -> 5-seed replication -> posterior fix -> distribution-level "
        "encoder -> mean-map identifiability -> CMS-sim paired sample decision -> paper skeleton). "
        "Sections 1.75-1.77 remain current context."
    )
    t = t[:start] + new_pointer + t[end:]
    p.write_text(t, encoding="utf-8")
    print("pointer updated")
else:
    print("pointer not found")
