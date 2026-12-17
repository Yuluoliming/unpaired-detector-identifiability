"""Close out: put the gate-A result in the abstract and register the new artifacts.

The abstract already says the pass count is not a measurement. Gate A shows something
stronger: the mean deviation changes SIGN across legitimate analysis choices, so no
summary statistic of the closure is stable. That belongs in the abstract because it is
the paper's sharpest negative statement.
"""
import pathlib

# --- 1. abstract
p = pathlib.Path("paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

old = (r"""Because those terms are
comparable, we do not headline a slice count: the same model closes between 13 and 28
of 36 slices depending on the tail budget alone. What is stable is the peak position,
which agrees with the data to $0.0006$--$0.0075$ percentage points and does not depend
on the tail model.""")
new = (r"""Because those terms are
comparable, we do not headline a slice count: the same model closes between 13 and 28
of 36 slices depending on the tail budget alone. Nor is any other summary of the
closure stable: the mean width deviation changes sign across legitimate analysis
choices, running from $-9.9\%$ to $+4.1\%$, so the closure cannot state the
simulator's accuracy in either direction. What is stable is the peak position, which
agrees with the data to $0.0006$--$0.0075$ percentage points and does not depend on the
tail model.""")
assert old in s, "abstract paragraph not found"
s = s.replace(old, new, 1)
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("abstract: gate A added")

# --- 2. manifest
q = pathlib.Path("code/make_manifest.py")
t = q.read_text(encoding="utf-8")
t = t.replace('    "results/ml/z_ablation.json": "the with-Z vs no-Z ablation",',
              '    "results/ml/z_ablation.json": "the with-Z vs no-Z ablation",\n'
              '    "results/ml/width_deficit.json": "per-arm width deficit field",\n'
              '    "results/ml/gate_a_verdict.json": "gate A: the deficit is not a systematic",\n'
              '    "results/ml/parameter_posterior.json": "the calibrated parameter posterior",\n'
              '    "results/ml/benchmark_seed_robustness.json": "benchmark across three seeds",')
q.write_text(t, encoding="utf-8", newline="\n")
print("manifest extended with four artifacts")
