from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_task_headroom.py")
t = p.read_text(encoding="utf-8")

# imports
t = t.replace("import argparse\nimport json\nimport sys\nfrom pathlib import Path",
              "import argparse\nimport hashlib\nimport json\nimport sys\nimport zlib\nfrom pathlib import Path")

# docstring: correct the improvement definition (floor-free, per audit item 6/4)
t = t.replace(
"""Every mass number is reported with its identity and finite-sample floor and the CLAUDE.md
section-4 gauge. Paired replay data is used for training the per-event/posterior maps, i.e.
the *best case*; if even that is at the ceiling, the ceiling is informational, not an
optimisation failure.""",
"""Every mass number is reported with the paired-identity W1 as the reference and the
independent-sample finite-sample floor alongside it. On this bench truth and reco are paired
(reco = truth + detector noise), so the independent-sample floor exceeds the paired identity
W1 and the CLAUDE.md section-4 floor-normalised gauge is **not** used; the reported improvement
is `1 - W1(candidate, truth) / W1(paired identity)`. Paired replay data is used for training
the per-event/posterior maps, i.e. the *best case*; if even that is at the ceiling, the ceiling
is informational, not an optimisation failure.""")

# stable subset seed + recorded indices (audit item 6)
old = """        rng = np.random.default_rng(20261019 + abs(hash(sample)) % 1000)
        subset = np.sort(rng.permutation(len(xs_train))[: int(args.train_budget)])"""
new = """        # Stable per-sample seed: Python's hash() is salted per process (PYTHONHASHSEED), which
        # made the paired subset irreproducible across runs (audit 2026-10-19, item 6).
        subset_seed = 20261019 + zlib.crc32(sample.encode("utf-8")) % 1000
        rng = np.random.default_rng(subset_seed)
        subset = np.sort(rng.permutation(len(xs_train))[: int(args.train_budget)])
        subset_record = {
            "seed": int(subset_seed),
            "n": int(len(subset)),
            "budget": int(args.train_budget),
            "indices_sha256": hashlib.sha256(subset.astype(np.int64).tobytes()).hexdigest(),
            "indices_head": subset[:20].astype(int).tolist(),
        }"""
assert old in t
t = t.replace(old, new, 1)

# record the subset in the payload
t = t.replace("""        payload["samples"][sample] = {
            "n_train_pairs": int(len(xs_train)),""",
"""        payload["samples"][sample] = {
            "paired_subset": subset_record,
            "n_train_pairs": int(len(xs_train)),""")

# fix the stale top line of the generated RESULTS.md
t = t.replace('''        "Headroom = fraction of the identity-to-floor excess that the task removes "
        "(1 = at the finite-sample floor, 0 = no better than the input).",''',
'''        "Improvement = 1 - W1(candidate, truth)/W1(paired identity, truth). The independent-sample "
        "finite-sample floor is reported for reference only: on this paired bench it exceeds the "
        "paired identity W1, so no floor-normalised gauge is used (audit 2026-10-19).",''')

# correct the trailing read bullets to use improvement wording
t = t.replace('''        "* the distribution-level deconvolution is the only task that removes a sizeable fraction "
        "of the paired-identity W1; that is the headroom a trained unfolding "''',
'''        "* the distribution-level deconvolution is the only task that improves materially on the "
        "paired-identity W1 (36-67% reduction; the residual is 33-64%); that is the headroom a trained unfolding "''')

p.write_text(t, encoding="utf-8")
print("H1 reproducibility + wording patched")
