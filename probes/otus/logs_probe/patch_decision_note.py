from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/width_estimator_decision_2026-10-19.md")
t = p.read_text(encoding="utf-8")
t = t.replace("""## 7. Caveats / boundaries""",
"""## 6.5 Implementation note and pipeline cross-check

**Implementation of plan A.** The calibrated amplitude is baked into the **declared kernel
tables** (all twelve |eta| offsets and slopes multiplied by s* = 0.740588), exactly the project's
hand-calibration pattern (`Run_H_kneeAmp` = kneeStd tables x 1.10). The `structured_scale` route
(one trainable scalar pinned by a 2e-6 clamp band) was tried first and correctly rejected by the
trainer's parameter-activity guard: a parameter pinned by its clamp receives no gradient, and a
dead trainable branch violates the activity contract (memory 1.45). A frozen amplitude must be
declared as kernel tables, not kept as an unreachable trainable.

**Pipeline cross-check on retained arms** (canonical RMS readout, `scripts_joint/canonical_width_readout.py`):

| run (best checkpoint) | amplitude | J/psi canonical ratio | Z canonical ratio | Upsilon 1S / CMS |
|---|---|---|---|---|
| `Run_H_kneeAmp` (old declared 1.10) | 1.10 (tables) | **1.5401** [1.5169,1.5684] | **1.4374** [1.4306,1.4437] | 0.9773 |
| `Run_J_structscale` (marginal-trained, best epoch scale 0.947) | 0.947 | 1.3255 [1.3049,1.3510] | 1.2354 [1.2292,1.2408] | 0.8470 |

The readout scales linearly with the amplitude (1.5401 x 0.7406/1.10 = 1.037, matching the
plan-A prediction 1.0345), which validates the readout pipeline and the structural-response
argument. The Upsilon readout has a ~2 % bin-resolution quantization (20 MeV fit bins); the
plan-A deficit (33 %) is far larger than that and is not an artefact of the fitter.

## 7. Caveats / boundaries""")
p.write_text(t, encoding="utf-8")
print("decision doc patched with implementation note and cross-check")
