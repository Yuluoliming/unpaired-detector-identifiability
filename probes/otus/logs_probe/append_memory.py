from pathlib import Path
p = Path("memory.md")
t = p.read_text(encoding="utf-8")
section = """

### 2026-10-17 (night) — known-K information programme: the per-event inverse is at its ceiling, and the marginal objective is blind to the response (section 1.74)

**artifact-measured on the Delphes P1a pilot, plus 5 new CMS seed runs.** New files only:
nothing under `data/`, no existing checkpoint, run directory or analysis artefact was
modified. Code: `scripts_bench/` (8 new scripts + README), `tests/test_bench_common.py`
(9 contract tests; full suite **787 OK, 2 skipped**, was 778 OK / 2 skipped). Protocol and
pre-declared readouts: `docs/known_k_information_plan_2026-10-17.md`. Results:
`docs/known_k_information_2026-10-17.md`; artefacts under
`outputs/cms_Joint/bench_information/{bayes_reference,unpaired,paired,diagnostic_power,forward_budget,unfolding,seed_robustness,figures}/`.
Why this programme: the 2026-10-15 audit ordered the known-simulator encoder test before
expanding training, and the 2026-10-17 cleanup had completed the engineering layer.

**Lead analytic ceiling (`scripts_bench/known_k_bayes_reference.py`).** artifact-measured,
minimum-MSE linear-Gaussian predictor from the replay noise covariance (+64 draws/event),
scored with the project's own normalised error on the test split. Identity vs linear
reference ratio: **1.0008 (jpsi) / 0.9984 (upsilon) / 0.9966 (z)**; the affine map fitted
on the pairs is *worse* than identity (1.027 / 1.023 / 0.997). 99 %+ of the per-event mass
residual is irreducible detector resolution (within-event scatter 39.0 of 39.3 MeV jpsi,
114.5 of 115.3 MeV upsilon, 1247 of 1257 MeV z). **The identity is the per-event ceiling**:
the accepted "encoder beats identity" endpoint has at most 0.34 % headroom.

**Q1 unpaired marginal-only (`known_k_unpaired.py`, 58 min CPU, 3 samples x 3 seeds).**
artifact-measured + hypothesis. The marginal SWD objective is numerically blind to the true
response: contrast(identity - true card) = **+0.0001 +- 0.0001** at n=2048, 128 projections
(floor 0.040-0.053); flat over amplitude factor k=0..2; wrong |eta| shape, flat sigma and
30 % common mode all |delta| <= 0.0002; the cross-scrambled negative control is visible at
2.5-3.8x floor. Projected contrast/floor <= 2e-3 at 128/512/1024 projections and N up to
3056-3499; extrapolated first visibility **N ~ 1e8 (1e7-1e9)**, flagged as extrapolation.
The anchored model (starts exactly at identity) leaves the ceiling only into noise: encoder
mean ratio 1.66/2.17/1.01, **0/9 cells beat identity**; decoder amplitude init sweep has no
common fixed point (final spans 4.7-7x across inits) and the learned/card amplitude is
0.38-0.69, flat in |eta|, missing the card's rising |eta| dependence by 35-88 %.
CORRECTION of the earlier probe reading: the plain MLP under the honest disjoint-batch
protocol is a NEAR-MINIMISER of the objective (jpsi dec term 0.0469/0.0440/0.0487 vs
identity 0.0476, floor 0.0479) while its response is 4-36x wrong -> **non-identifiability,
not an optimisation failure**. Supplementary: for upsilon the pair-mass marginal carries
real signal that the 8-D random-projection SWD cannot see (hypothesis: O(s^2) imprint on
linear projections vs floor).

**Q2 paired inverse and pairing budget (`known_k_paired.py`, 796 s CPU).**
artifact-measured. Even 100 % pairing does not beat identity: pair_gauss/identity =
**1.0036 / 1.0091 / 0.9960** (jpsi/upsilon/z), all CIs include 1; the replay-augmented
oracle (31k pairs) gives **1.0008 / 0.9972 / 0.9944**, agreeing with the analytic ceiling to
0.00/0.12/0.22 % absolute. Budget curve saturates at **N* = 500 / 500 / 250** pairs
(1.1x of N=all; log-log slopes -0.09/-0.07/-0.06). The amortised Gaussian posterior is
**calibrated** at N=all in all three samples (coverage68 0.711/0.691/0.712, coverage95
0.940/0.932/0.940, pull std 1.010/1.082/1.035; bands first met at N=2500/1000/2500), but
the oracle's pull std 1.16 (jpsi) / 1.12 (z) shows the diagonal-Gaussian family, not the
budget, then limits width calibration. Shuffled-pair control fails at **40x / 41x / 28x**
identity (audit P0 #3 answered). **Read: pairing buys a calibrated posterior, not a better
point estimate.**

**Q3 diagnostic power (`known_k_diagnostic_power.py`).** artifact-measured. Four named
blind spots: (1) the primary marginal family (mass W1/KS, pair-pT W1/KS, robust half-width,
C2ST) is EXACTLY permutation-invariant to a correspondence-destroying response (max
marginal |effect| 2.0 sigma; paired log-pT residual rms +2970/+1741/+1380 sigma); pair-pT KS
and C2ST miss even a 100 % response failure (max 1.25 / 0.84 sigma); (2) the mass
robust-half-width ratio cannot see heavy tails at fixed core width (1/3 samples at 5 sigma)
while mass W1 sees them in 3/3; (3) the conditional width panel is blind to a
width-preserving 30 %-variance common-mode error (+0.3/-0.9/-1.9 sigma) while the
mu-/mu+ residual-correlation test sees it (+9.8/+11.7/+10.7 sigma) - quote the width
certificate with the factorisation test; (4) the encoder normalised_error **rewards a 30 %
too-narrow response** (-6.0/-5.1/-8.7 sigma) - an evaluation pathology, not a proof about
the training loss. What works: the conditional width/bias panel sees 30 % width errors at
-50/+50 to -58/+58 sigma (replay mode) and -25/+30 sigma in a CMS-like single-observation
mode, with 5-sigma MDE 2.6-3.3 % pooled (5.1-6.3 % single-observation) and 5-19 % per cell.
Sample-size scope: width blindness of the marginal metrics is measured at ~2k test events;
the permutation-invariance and encoder-monotonicity results are structural.

**Q5 forward-response pairing budget (`known_k_forward_budget.py`).** artifact-measured.
Marginal-only decoder conditional width ratio **0.127** (deterministic decoder - no
stochastic channel; the transferable statement is the sign, not the magnitude). With the
marginal losses kept plus a paired lognormal NLL on N nested pairs: 0.898 (10) -> 1.055
(25) -> 0.87-0.93 plateau -> **0.926 [0.881, 0.950] at full pairing**; the strict
pre-declared N* (every seed in [0.9,1.1], sustained) is **not reached** (sustained
mean-inside N=2500). The supervised paired-only reference reaches **1.048 [1.040,1.054]**
inside the band on every sample (and 1.056 already at N=1000) while the like-for-like
marginal+paired arm at N=1000 is 0.874. **Read: the data and the decoder class are
sufficient; the marginal term's drag is the limitation - the next training should stage or
re-weight the objective, not collect more pairs.** Per-sample full-pairing ratio: jpsi
0.996, upsilon 1.020, z 0.694 (Z fails). Mass width too narrow in every sample at full
pairing (jpsi 32.8 vs card 39.4 MeV; upsilon 114.3 vs 116.4; z 644.9 vs 1238.4). Marginal
regression not broken (pair-pT W1 gauges 0.97-0.99).

**Q6 distribution-level unfolding (`known_k_unfolding.py`).** artifact-measured, Lead.
Richardson-Lucy with the kernel measured from replay, 100 fixed iterations, data =
test-split reco mass. Mass W1 identity -> unfolded: jpsi **14.0 -> 7.2 MeV** (51.3 %,
pre-declared <= 50 % narrowly missed), upsilon **83.0 -> 27.4 MeV** (33.0 %, width 120 ->
40 MeV robust half-width; pre-declared < 1/3 narrowly missed). Formal miss on both margins,
recorded; the direction and magnitude are the constructive result: **distribution-level
unfolding improves where no per-event map can improve at all.**

**Q4 CMS seed replication (`Run_H_kneeAmpTrain_s1..s5`).** [[SEEDS]]
Pre-declared rule: SUCCESS (robust negative) all five 1S/CMS ratios < 0.85; FAILURE any
>= 0.95. Readout = memory 1.69 convention (stage-1 best, whole-prior decode, component
selected after decoding, continuum-reweighted prior, fitted peak / 84.42 MeV); the
reference seed 1701 reproduces 0.788 by the same driver (published 0.782). Amplitude
readout (memory 1.49) per seed: total injected 0.01061 (s1, 0.905 of shipped) and 0.00902
(s2, 0.770); factor median 0.761 / 0.540, i.e. the downward amplitude collapse replicates
but its depth is seed-dependent.

**What changes for the project (proposal).** (1) Retire the per-event "encoder beats
identity" endpoint: identity is the ceiling (0.34 % headroom) and the accepted evaluation
rewards narrowing; replace with distribution-level unfolding (+ posterior sampling when a
kernel is supplied). (2) Do not try to identify the response from unpaired marginals at
this data volume: the objective is blind to it (contrast 1e-4) and the amplitude is not
identified; the existing hand-calibrated kernel stays as a **declared calibration**, not as
a learned result. (3) The forward width is fixable with paired information: ~1000 pairs are
sufficient for a supervised fit, but a marginal+paired objective drags it to 0.88-0.93 until
the composition is changed - the next joint-training arm should stage/re-weight the
marginal term, first on the bench and then with a small CMS-simulation calibration sample.
(4) Diagnostics: use the conditional panel + mu-/mu+ correlation test as the acceptance
criteria; marginal W1/KS/pair-pT/C2ST alone cannot certify the response. (5) Seed
replication is mandatory before quoting a CMS width ratio.

**Still open.** (a) A paired-calibration objective/staging arm on the bench (Q5 suggests it
is the deciding experiment for the forward width); (b) a CMS-simulation paired sample of
~1000 events, or a declared-surrogate decision, which is a data-production task on the Linux
VM; (c) whether the project re-frames the main paper as diagnostics + information budget +
calibrated forward simulator (user decision); (d) run a second seed batch for any new main
claim; (e) the Q1/Q5 model classes do not save checkpoints, so their results are
`results.json`-only (artifact, not re-scorable checkpoints).
"""
if "section 1.74" not in t:
    t = t.rstrip() + section
    p.write_text(t, encoding="utf-8")
    print("appended section 1.74;", len(section), "chars")
else:
    print("already present")
