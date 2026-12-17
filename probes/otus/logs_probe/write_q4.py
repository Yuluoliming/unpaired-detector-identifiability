from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/known_k_information_2026-10-17.md")
t = p.read_text(encoding="utf-8")
old_start = t.index("## 8. Q4 — CMS seed replication")
old_end = t.index("## 9. What this means for the next training")
old = t[old_start:old_end]
new = """## 8. Q4 — CMS seed replication

Source: `outputs/cms_Joint/Run_H_kneeAmpTrain_s1..s5/` +
`outputs/cms_Joint/bench_information/seed_robustness/{results.json,RESULTS.md}`, figure
`fig4_seed_replication.png`. Five new 20-epoch stage-1 runs of the trainable-amplitude arm
(`configs_joint/cms_Joint_runH_kneeAmpTrain_s{1..5}.yaml`, seed 1..5, everything else
inherited) plus the retained seed-1701 reference re-read under the identical convention.
The data split is **byte-identical across all six runs** (`joint_split_manifest.json`
x_train/z_train sha256 equal), so this is a pure training-RNG replication, not a
data-resampling one. Readout = memory §1.69 convention; the driver imports the existing
estimator unmodified and reproduces the reference at **0.78184** against the recorded
0.782.

| run | seed | 1S sigma [MeV] | /CMS | injected-scatter scale | factor median | lower-clamp frac. |
|---|---|---|---|---|---|---|
| reference | 1701 | 66.0 | 0.782 | 0.866 | — | 57.8 % |
| s1 | 1 | 71.5 | **0.847** | 0.906 | 0.761 | 22.9 % |
| s2 | 2 | 59.0 | **0.699** | 0.770 | 0.540 | 52.3 % |
| s3 | 3 | 69.0 | **0.817** | 0.887 | 0.559 | 48.9 % |
| s4 | 4 | 65.0 | **0.770** | 0.846 | 0.525 | 54.8 % |
| s5 | 5 | 63.5 | **0.752** | 0.818 | 0.514 | 57.8 % |

**Pre-declared rule: SUCCESS (robust negative) fires** — all five ratios < 0.85, none near
the 0.95 failure boundary; the honest-composition (CKKW-L) prior agrees within ≤0.006 per
seed (mean 0.776). **But the important qualification is that 0.782 is not a seed-stable
point value:** the five seeds span **0.699-0.847, mean 0.777, spread 0.148, sample std
0.058**, and s1 sits 0.003 from the pre-declared line. What replicates is "clearly below
CMS" and the amplitude collapse (implied scale 0.77-0.91, factor median 0.51-0.76,
lower-clamp fraction 23-58 % in all five seeds) — not the precise 0.782. The paper must
quote the range and mean. A second, cleaner statement also replicates: the **in-domain**
J/ψ and Z within-z width ratios are nearly seed-independent (J/ψ 0.753-0.774, Z
0.620-0.627; reference 0.772/0.625) while the OOD Υ(1S) ratio varies — hypothesis: the
seed variance lives in the untrained region, not in the trained regions; not claimed as
more than a hypothesis.
"""
t = t.replace(old, new)
t = t.replace("| Q4 | is the 0.782x CMS trainable-arm result seed-robust? | [[Q4]] |",
              "| Q4 | is the 0.782x CMS trainable-arm result seed-robust? | **direction yes, value no**: all five seeds < 0.85 (mean 0.777, range 0.699-0.847, std 0.058); quote the range, not 0.782 |")
p.write_text(t, encoding="utf-8")
print("Q4 section written, placeholders left:", t.count("[[") + t.count("PENDING"))
