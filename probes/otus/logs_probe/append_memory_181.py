from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/width_estimator_decision_2026-10-19.md")
t = p.read_text(encoding="utf-8")
t = t.replace("""The readout scales linearly with the amplitude (1.5401 x 0.7406/1.10 = 1.037, matching the
plan-A prediction 1.0345), which validates the readout pipeline and the structural-response
argument. The Upsilon readout has a ~2 % bin-resolution quantization (20 MeV fit bins); the
plan-A deficit (33 %) is far larger than that and is not an artefact of the fitter.""",
"""The readout scales linearly with the amplitude (1.5401 x 0.7406/1.10 = 1.037, matching the
plan-A prediction 1.0345), which validates the readout pipeline and the structural-response
argument. The Upsilon readout has a ~2 % bin-resolution quantization (20 MeV fit bins); the
plan-A deficit (33 %) is far larger than that and is not an artefact of the fitter.

**Trained-arm confirmation (Run_A_inDomainCalib, 20-epoch stage-1, completed 2026-10-19).**
Canonical readout of the trained checkpoint (`outputs/cms_Joint/bench_information/plan_A_readout/RESULTS.md`):
J/psi **1.0351 [1.0190, 1.0547]**, Z **0.9639 [0.9591, 0.9682]**, Upsilon 1S **0.6693** - matching
the structural prediction to <1e-3 and confirming that encoder training cannot move the declared
response. **Plan-A width acceptance: PASS** (both in-domain canonical ratios inside [0.9,1.1];
worst 3.6 %). The Upsilon out-of-sample prediction is confirmed at 0.6693 x CMS.""")
p.write_text(t, encoding="utf-8")
print("decision doc: trained-arm confirmation added")

p = Path("memory.md")
t = p.read_text(encoding="utf-8")
section = """

### 2026-10-19 (night) - plan A implemented and confirmed: declared kernel x s*, canonical readout (section 1.81)

**artifact-measured.** Plan A was implemented as a **declared-kernel** arm (the structured_scale
pin was rejected by the parameter-activity guard: a clamp-pinned trainable receives no gradient and
is a dead branch; memory 1.45), i.e. `Run_A_inDomainCalib` = kneeStd tables x s* = 0.7405882545,
config `configs_joint/cms_Joint_Run_A_inDomainCalib.yaml`, dry-run + smoke passed, 20-epoch stage-1
trained, Upsilon never opened by the run. Canonical readout
(`scripts_joint/canonical_width_readout.py`, tracked result
`outputs/cms_Joint/bench_information/plan_A_readout/RESULTS.md`):
- **J/psi canonical ratio 1.0351 [1.0190,1.0547]**, **Z 0.9639 [0.9591,0.9682]** -> both inside the
  pre-declared [0.9,1.1] band (worst 3.6%) -> **plan-A width acceptance PASS**.
- **Upsilon 1S out of sample 0.6693 x CMS (56.5 MeV)** -> the in-domain calibration does NOT
  extrapolate; the 33% deficit is confirmed (not a fitter artefact; fitter quantization ~2%).
- trimmed tail sensitivity at s*: J/psi 0.8773, Z 0.9276 (-15.8 pp / -3.6 pp vs canonical); the
  tail systematic remains the dominant uncertainty (a tail-consistent calibration would give
  s* ~0.80-0.84 and Upsilon ~0.72-0.76, still 24-28% narrow).
- reference arms under the same canonical readout: Run_H_kneeAmp (declared 1.10) 1.5401/1.4374,
  Upsilon 0.9773; Run_J_structscale (best-checkpoint 0.947) 1.3255/1.2354, Upsilon 0.8470 -
  linear in amplitude as expected (validates the readout and the structural-response argument).

**Status/next.** The canonical estimator is fixed and plan A is pre-registered + confirmed at the
width level. Remaining for plan A/paper: (1) high-pT kernel-law / tail systematic study (the
canonical RMS is tail-dominated; this is also the precursor of plan C); (2) any encoder/marginal
claims need the 5-seed rule (the width claim does not); (3) re-fit the older ladder/shape-scan
tables under the canonical RMS convention before quoting them; (4) Upsilon 1S paper number should
use the full seed_readout pipeline (the canonical readout fitter has ~2% bin quantization).
"""
if "section 1.81" not in t:
    t = t.rstrip() + section
    p.write_text(t, encoding="utf-8")
    print("appended 1.81")
else:
    print("already present")
start = t.find("> **Current pointer (2026-10-19, latest):**")
if start != -1:
    end = t.find("\n\n", start)
    new_pointer = (
        "> **Current pointer (2026-10-19, final):** see **section 1.81 at the end of this file** - "
        "canonical estimator fixed (variance-consistent RMS, full cached splits, split-1 calibration "
        "/ split-2 assessment, bootstrap + trimmed-tail sensitivity); plan A pre-registered and "
        "implemented as a declared kernel x s*=0.740588; trained-arm canonical readout J/psi 1.0351 "
        "[1.0190,1.0547], Z 0.9639 [0.9591,0.9682] (both in band), Upsilon 1S OOS 0.6693 x CMS. "
        "Tail systematic is the dominant remaining uncertainty; high-pT kernel-law study is the next "
        "technical step. Section 1.79 (audit corrigendum) and 1.78 (Method inventory) remain context."
    )
    t = t[:start] + new_pointer + t[end:]
    p.write_text(t, encoding="utf-8")
    print("pointer updated")
