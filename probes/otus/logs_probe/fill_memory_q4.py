from pathlib import Path
p = Path("memory.md")
t = p.read_text(encoding="utf-8")
old = """**Q4 CMS seed replication (`Run_H_kneeAmpTrain_s1..s5`).** [[SEEDS]]
Pre-declared rule: SUCCESS (robust negative) all five 1S/CMS ratios < 0.85; FAILURE any
>= 0.95. Readout = memory 1.69 convention (stage-1 best, whole-prior decode, component
selected after decoding, continuum-reweighted prior, fitted peak / 84.42 MeV); the
reference seed 1701 reproduces 0.788 by the same driver (published 0.782). Amplitude
readout (memory 1.49) per seed: total injected 0.01061 (s1, 0.905 of shipped) and 0.00902
(s2, 0.770); factor median 0.761 / 0.540, i.e. the downward amplitude collapse replicates
but its depth is seed-dependent."""
new = """**Q4 CMS seed replication (`Run_H_kneeAmpTrain_s1..s5`).** artifact-measured. Five new
20-epoch stage-1 runs, identical data split (joint_split_manifest x_train/z_train sha256
equal across all six runs -> pure training-RNG replication), readout = memory 1.69
convention with the existing estimator imported unmodified; the retained seed-1701
reference reproduces **0.78184** against the recorded 0.782. Ratios: s1 0.847, s2 0.699,
s3 0.817, s4 0.770, s5 0.752 -> **mean 0.777, range 0.699-0.847, spread 0.148, sample std
0.058**; the pre-declared SUCCESS (robust negative, all five < 0.85) rule fires, but
0.782 is NOT a seed-stable point value and s1 sits 0.003 from the line: quote the range
and mean, not 0.782. The amplitude collapse replicates in all five (implied scale
0.906/0.770/0.887/0.846/0.818, factor median 0.761/0.540/0.559/0.525/0.514, lower-clamp
fraction 22.9/52.3/48.9/54.8/57.8 %). The in-domain J/psi and Z within-z ratios are
nearly seed-independent (J/psi 0.753-0.774, Z 0.620-0.627; reference 0.772/0.625) while
the OOD Upsilon(1S) ratio varies - hypothesis: the seed variance lives in the untrained
region. Files: `outputs/cms_Joint/bench_information/seed_robustness/{results.json,
RESULTS.md}`, run dirs `Run_H_kneeAmpTrain_s1..s5/`, launcher
`scripts_bench/seed_robustness.ps1`."""
assert old in t
t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("memory Q4 filled; placeholders left:", t.count("[[SEEDS]]"))
