from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/h1_h2_encoder_task_2026-10-19.md")
t = p.read_text(encoding="utf-8")

t = t.replace(
"| sample | per-event ratio to identity | post. coverage68 /95 | point-map ensemble W1 (ratio) | posterior-sampling W1 (ratio) | distribution-level W1 (ratio) | distribution headroom |",
"| sample | per-event ratio to identity | post. coverage68 /95 | point-map ensemble W1 (ratio) | posterior-sampling W1 (ratio) | distribution-level W1 (ratio) | improvement = 1 - ratio (remaining fraction) |")

t = t.replace(
"""3. **Only the distribution-level task has headroom**: it removes 36-67 % of the
   paired-identity W1. That is the task an "encoder" should be trained for if the goal is
   unfolding - per-event metrics cannot see it and per-event maps actively work against it.""",
"""3. **Only the distribution-level task has headroom**: its W1 ratio to the paired identity is
   0.513 / 0.330 / 0.638, i.e. an **improvement of 36-67 %** (the remaining W1 is 33-64 % of the
   paired-identity value). Careful wording for the paper: "improves by 36-67 %" or "retains
   33-64 % of the identity W1", not "headroom" without its reference. That is the task an
   "encoder" should be trained for if the goal is unfolding - per-event metrics cannot see it
   and per-event maps actively work against it.

**Evidence limits (2026-10-19).** H1 uses two seeds (0,1); the distribution arm is a
Richardson-Lucy prototype with a replay-measured 1-D mass kernel, **not a trained
distribution-level encoder** (that training is the next planned experiment). The per-event and
posterior maps are trained on paired replay data (best case), and all mass references are
paired-identity values with an independent-sample floor reported alongside, because the bench
truth/reco are paired (the CLAUDE section-4 gauge is not defined here). These results are
exploratory bench evidence, not a CMS claim.""")

t = t.replace(
"""5. **Overall**: the decision to remove the decoder trunk was correct **for the unpaired
   information budget**; the original OTUS decoder is restorable and substantially identifiable
   once ~10^3 paired events are available (multi-draw), with the caveat that the pair weight /
   mixing schedule matters for the deterministic part.""",
"""5. **Overall**: the decision to remove the decoder trunk was correct **for the unpaired
   information budget**; in this simplified bench model the OTUS-style decoder is restorable and
   substantially identifiable once ~10^3 paired events are available (multi-draw), with the
   caveat that the pair weight / mixing schedule matters for the deterministic part. The model
   tested here is a shared 3-layer MLP (128 hidden) with mean and log-width heads - a simplified
   OTUS-style decoder, not the project's 4x256 joint decoder - so restoring the real decoder
   still needs its own confirmation run.""")

t = t.replace(
"""* H2: 2 seeds; staged continuation is not Q7's reset recipe (deliberately, to isolate the
  effect); Z replay envelope leaves 630 usable events; the mean-map true value is tiny, so the
  activity/RMSE ratios are the informative read.""",
"""* H2: 2 seeds; the network is a simplified OTUS-style decoder (shared 3-layer MLP, 128 hidden,
  mean + log-width heads), not the project's 4x256 joint decoder; staged continuation is not
  Q7's reset recipe (deliberately, to isolate the effect); Z replay envelope leaves 630 usable
  events; the mean-map true value is tiny, so the activity/RMSE ratios are the informative read;
  the results are exploratory and the CMS decoder was not re-trained in this experiment.
* H1/H2 are bench-only (Delphes, known card law): they establish method behaviour, not a CMS
  detector response.""")

t = t.replace(
"""  * **Encoder**: train and validate it as a distribution-level unfolding (amortised
    deconvolution) / posterior with coverage, not as a per-event point inverse - H1 shows the
    per-event task is at the ceiling and using it as a generator is harmful (1.0-5.9x worse
    mass W1), while distribution-level deconvolution recovers 36-67 % of the paired-identity
    W1.""",
"""  * **Encoder**: train and validate it as a distribution-level unfolding (amortised
    deconvolution) / posterior with coverage, not as a per-event point inverse - H1 shows the
    per-event task is at the ceiling and using it as a generator is harmful (1.0-5.9x worse
    mass W1), while distribution-level deconvolution improves the mass W1 by 36-67 % relative to
    the paired identity (remaining 33-64 %). The amortised distribution-level encoder itself is
    not yet trained; H1's arm is an RL prototype baseline.""")

p.write_text(t, encoding="utf-8")
print("h1_h2 doc corrected")
