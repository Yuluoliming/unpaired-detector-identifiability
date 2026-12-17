from pathlib import Path
p = Path("memory.md")
t = p.read_text(encoding="utf-8")
section = """

### 2026-10-18 — A->B->C execution: structured response channel, surrogate paid-calibration sample, CMS unfolding; no trained arm beats the frozen declared calibration (section 1.75)

**artifact-measured on the CMS open-data joint model + Delphes known-K bench. New files only;
`data/`, existing checkpoints and run directories untouched. Code: `scripts_joint/joint_model.py`,
`joint_trainer.py`, `run_joint.py` (all config-gated, OFF by default), `scripts_bench/known_k_staged_calibration.py`
(structscale modes), `scripts_joint/cms_unfolding_prototype.py`; tests
`tests/test_joint_structured_scale.py` (48) - full suite **835 OK, 2 skipped** (was 787).
Session record: `docs/run_j_structscale_2026-10-18.md`; protocol:
`docs/validation_protocol_2026-10-18.md`.**

The user's plan A->B->C, after the question "can the noise part also be structured to avoid
training it?"

**A1 - bench probe `structscale` (Delphes known-K).** Frozen card shape + exactly ONE scale
`x = z + s*sigma_card(z)*(eps + 0.25 t4)/N`; 3 samples x 3 seeds. Marginal only: s settles at
**0.823 [0.816,0.835]** (stable ~18 % narrow - the project's 0.78-0.87 regime, NOT the free
per-event channel's 0.127). Paired NLL N=1000: **1.005 [1.003,1.008]** in band every seed.
**One-parameter delivered-width anchor, NO pairs: 0.997 [0.992,1.002], s=1.000, in band every
seed.** K ladder: K_conditional = 1.000 (rel rms 0.48 %), K_mass 1.006 (0.8 %), K per sample
2.145/6.622/62.414 GeV per unit injected log-pT, each s-independent to <1 %
-> **K is constant once the shape is frozen** (this is what made the old anchor attempts fail,
memory §1.67). Marginal cost of the anchor: mass W1 J/psi 3.47 MeV (identity 14.10, floor 9.40),
Upsilon 6.36 (82.72/12.37), Z 115.2 (305.2/835.0); pair-pT gauges 0.975-0.979. **Read: with a
frozen shape the width is recoverable with one calibrated parameter and no paired data; pairing
is needed only if the SHAPE must be learned (untested; bench shape is the known answer).**

**A2 - CMS implementation.** `noise_amplitude_mode: structured_scale` (one trainable scalar, or
one per kernel |eta| bin, init 1.10 clamp [0.5,2.0]; init provably equals the frozen kneeAmp
kernel; per-event sigma head stripped; response stays mass-blind) and `paired_calibration`
(config-gated lognormal-log-pT NLL on a declared pair file; MSE form kept machinery-only; reads
root /sample / per-sample layouts; filters match_status==0 & split==0; skips held-out regions
loudly; hard error if missing). `run_joint.py` gained a `Run_` alias and a
`width_anchor_preflight`. Also fixed a pre-existing idempotency crash that blocked the MEANOFF
lineage dry-run. Parameter report: 830,537 nominal / 415,269 trainable = encoder + exactly 1
scale. New configs `cms_Joint_Run_J_structscale{,_paired,_anchor}.yaml`.

**B - WSL + surrogate paired calibration.** WSL confirmed usable (Ubuntu, 32 cores; Delphes
3.5.1/Pythia8/ROOT in micromamba `hep`; pilot tree intact; 950 GB free). Produced a FRESH
Delphes surrogate pair sample (new seed 20261018, disjoint from the pilot's 20261007; same
pinned cards; 3 x 2500 events; **4843 matched train pairs**; manifest with card/input/output
sha256; misspec controls; `pilot_delphes/calibration/{delphes_pairs_calib.h5,RUN_MANIFEST.tsv,
run_delphes_calib.sh,README.md}`). Domain boundary: Delphes, NOT CMS, and its absolute
resolution is ~1.5x the CMS-required amplitude - machinery tests only, must never set the CMS
amplitude. A1's outcome means paired data is not needed for the width while the shape is frozen;
the sample remains the end-to-end data path for a future real CMS-simulation sample.

**C - CMS distribution-level unfolding + validation protocol.** `cms_unfolding_prototype.py`:
Richardson-Lucy (100 it) on the real CMS x_test marginal with the frozen model's decoded
mass-transfer kernel, truth = MG5 prior (model-assisted closure). Mass W1 identity ->
unfolded: J/psi **17.3 -> 7.5 MeV (44.0 % of identity)**, Z **814.2 -> 629.0 MeV
(77.3 %)**; robust half-widths 30.0 -> 9.6 MeV (J/psi), 3.639 -> 1.863 GeV (Z). Per-event
inversion cannot improve at all (Q2/§2), so this is the constructive alternative.
`docs/validation_protocol_2026-10-18.md` codifies evidence tiers T1-T3, allowed endpoints per
claim, the blind-spot checklist (correspondence, tails, common mode, narrowing, estimator
identity), acceptance rules (all primaries, >=5 seeds, declared/nested calibration info) and a
per-claim reporting template; it retires the per-event encoder normalised error as a headline.

**Run J (CMS, 3 x 20-epoch stage-1, single seed each, exploratory; new run dirs).** Only the
one structured scale differs; scale init 1.10 in every arm:
- `Run_H_kneeAmp` frozen declared calibration (reference): scale 1.10 frozen, 1S/CMS
  **0.995-1.007**, J/psi within-z 0.836, Z 1.243.
- `Run_J_structscale` marginal only: scale **0.926**, 1S **0.871**, J/psi 0.720, Z 1.072
  (the marginal objective drags the single scale down, still descending at epoch 20).
- `Run_J_structscale_anchor` + declared width anchor w=20: scale **1.0585**, 1S **0.965**,
  J/psi 0.806, Z 1.197. The anchor resists most of the drag but **its own pre-declared
  criterion fails** (injected-RMS/target 1.444 J/psi / 1.357 Z vs required [0.90,1.10]) - the
  same statistic-vs-quantity failure class as §1.58-§1.60, so the anchor is NOT certified.
- `Run_J_structscale_paired` + paired NLL on the Delphes surrogate (machinery demo): scale
  **0.9985**, 1S **0.918**, J/psi 0.761, Z 1.132 - the surrogate implies a scale below the
  CMS-declared 1.10, empirically confirming it must not set the CMS amplitude.
**Read: no trained arm beats simply freezing the declared calibration.** With the current
objectives and no real CMS-simulation pairs, the response width should be declared (frozen);
a learned width needs (a) a corrected anchor functional or (b) a real CMS-simulation paired
sample (~1000 pairs; Q5/Q7/Q8 already showed they land in band).

**Still open.** (a) A corrected width-anchor functional consistent with the structured kernel
(the A1 bench anchor used the known card target; the CMS target derivation is the failing
piece); (b) a real CMS-simulation paired sample (data production) or an explicit decision to
keep the declared calibration and not claim learned width; (c) 5-seed replication of any Run J
arm before a main claim; (d) the shape itself remaining declared (Delphes-card-derived) is a
boundary of all Run J results.
"""
if "section 1.75" not in t:
    t = t.rstrip() + section
    p.write_text(t, encoding="utf-8")
    print("appended section 1.75")
else:
    print("already present")
