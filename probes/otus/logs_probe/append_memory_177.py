from pathlib import Path
p = Path("memory.md")
t = p.read_text(encoding="utf-8")
section = """

### 2026-10-19 - H1/H2: per-event inverse is at its ceiling; the OTUS decoder trunk is learnable with paired information (section 1.77)

**artifact-measured on the known-K Delphes bench; no CMS claim. New files:
`scripts_bench/known_k_task_headroom.py`, `scripts_bench/known_k_learned_decoder.py`,
`outputs/cms_Joint/bench_information/task_headroom/{results.json,RESULTS.md}`,
`outputs/cms_Joint/bench_information/learned_decoder/{results.json,RESULTS.md}`,
figures `fig12_task_headroom.png`, `fig13_learned_decoder.png`; record
`docs/h1_h2_encoder_task_2026-10-19.md`. Suite 835 OK / 2 skipped.**

These two bench experiments answer the architecture question raised after the structured-response
line ("keep pressing the parameterization or change the architecture?").

**H1 - inverse-task headroom (paired-replay training, best case, N=2500; 2 seeds; distribution
arm = RL deconvolution with the replay-measured mass kernel).** Mass references are
same-estimator paired-identity W1s: the bench truth/reco are paired, so the independent-sample
floor (18.09/6.87/368.39 MeV) exceeds the identity W1 (14.10/82.72/305.18 MeV) and the CLAUDE
section-4 gauge is not applicable here (recorded).
- per-event encoder ratio to identity: 1.0107 (J/psi), 1.0316 (Upsilon), 1.0026 (Z) - at the
  identity ceiling (Q2 analytic ceiling ~0.997); no headroom, even with pairs.
- using the per-event map as a generator is WORSE than identity: point-map ensemble mass
  W1/identity 1.85 / 1.04 / 1.04; posterior-sampling 5.94 / 1.49 / 1.46. Posterior 68/95
  coverage is in the declared bands but pull std is unstable (1.06-1.65; collapsed coordinate
  in some seeds) - not certified as calibrated; calibration is not resolution.
- distribution-level RL removes 48.7 % (J/psi), 67.0 % (Upsilon), 36.2 % (Z) of the
  paired-identity W1 (unfolded 7.17 / 27.42 / 193.41 MeV). **Only the distribution-level task
  has headroom** - that is the task an "encoder" should be trained for; per-event metrics
  cannot see it and per-event maps work against it.

**H2 - does paired correspondence make the OTUS decoder trunk learnable?**
Decoder = shared 3-layer MLP trunk -> per-muon mean shift mu(z) and log width sigma(z):
log(pT_rec/pT_true) = mu - sigma^2/2 + sigma*eps. Identity-mean control is Q5's SigmaDecoder.
Pairs = replay MULTI-draw pairs (1000 events x 8 draws = 8000; Z envelope leaves 630 events ->
5040), because with one draw per event mu is degenerate with the noise. 2 seeds; width band
[0.9,1.1]; card true mean shift -s^2/2 ~ 1.6e-4.
- unpaired marginal + identity mean: width collapses 0.159/0.131/0.029 (Q5 regime reproduced).
- unpaired marginal + learned trunk: width stays ~1.1-1.36 but the trunk becomes a TRANSPORT
  MAP: mean-map activity 4e-3-1.2e-2 = 25-65x the true mean; mass W1/identity improves to
  0.50/0.28/0.59 while pair-pT W1/identity degrades to 1.6/2.9/1.5. Not the response.
- pairs only + identity mean: width in band every seed (1.052/1.032/1.026).
- pairs only + learned trunk: width in band every seed (1.050/1.029/1.031), sigma/card
  ~1.01-1.02, mass W1/identity 0.27/0.11/0.42 (better than identity), mean-map activity
  1.7-2.3e-3 ~10x the true mean -> substantially (not exactly) identified; K=8 draw noise
  leaves a ~10x residual.
- staged continuation from the collapsed marginal state (`marginal+pairs`, identity mean)
  recovers only 0.863/0.986/0.563 - consistent with Q7: reset/initialisation is part of the
  recipe. Mixing a free mean map with the unpaired marginal stays in the transport-map solution
  even at pair weight 10 (activity 1e-2); the clean restoration is pairs-first.
- shuffled-pair control explodes (width 15.0-15.9) - correspondence carries the information.

**Read for the architecture**: (1) keep the OTUS dual-flow architecture; change the encoder's
TASK (distribution-level/posterior, not per-event point) and the INFORMATION BUDGET, not the
network class. (2) Removing the decoder trunk was correct for the unpaired budget; with ~10^3
paired events (multi-draw) the original OTUS decoder trunk is restorable and substantially
identifiable, and it improves the mass distribution. (3) On CMS no paired sample exists, so the
CMS model stays on the declared structured response until one exists. (4) H1's negative results
also mean: do not headline per-event encoder resolution; use identity/paired-identity references
and report distribution-level gains.

**Still open**: (a) H1's posterior pull instability needs a fix if the posterior is to be a
product; (b) H2's exact mean-map identification needs K>8 draws or a tethered/Target-decay mean
map (proposal); (c) a real CMS-simulation pair sample (orders of magnitude scoping only);
(d) retraining the CMS joint model with a distribution-level encoder objective is the natural
next architecture experiment.
"""
if "section 1.77" not in t:
    t = t.rstrip() + section
    p.write_text(t, encoding="utf-8")
    print("appended 1.77")
else:
    print("already present")
# pointer
t = p.read_text(encoding="utf-8")
old = "> **Current pointer (2026-10-18 evening):** see **§1.76 at the end of this file**"
if old in t:
    idx = t.index(old)
    end = t.index("\n\n", idx)
    new = ("> **Current pointer (2026-10-19):** see **§1.77 at the end of this file** — H1/H2 on the known-K\n"
           "> bench: the per-event inverse is at its identity ceiling and using it as a generator worsens\n"
           "> the spectrum; only distribution-level deconvolution has headroom (36-67 % of the paired\n"
           "> identity W1). The OTUS decoder trunk is restorable and substantially identifiable with ~10^3\n"
           "> paired multi-draw events (pairs-first), while a free mean map under the unpaired marginal is a\n"
           "> transport map. CMS has no paired sample yet, so the CMS model keeps the declared structured\n"
           "> response. §1.76 (width-target feasibility) and §1.75 (A->B->C execution) remain current context.")
    t = t[:idx] + new + t[end:]
    p.write_text(t, encoding="utf-8")
    print("pointer updated")
