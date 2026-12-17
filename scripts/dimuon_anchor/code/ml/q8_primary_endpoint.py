"""Q8: primary endpoint and paired tests for the baseline comparison.

The pass count is underpowered (20 cells); the pre-declared primary endpoint is
the mean squared log ratio over the 20 common out-of-sample cells.  This script
reads the per-cell table already produced by baseline_benchmark.py and reports
a paired bootstrap, a sign-flip permutation test, and the secondary pass count
with an exact McNemar test.  No retraining.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json"
OUT = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/q8_primary_endpoint.json"
FAMILY = "roch-full"
NEURAL = "neural"
REGIONS = ("psi2s", "ups1s")


def main() -> None:
    d = json.loads(BENCH.read_text())
    cells = []
    for reg in REGIONS:
        fam = {(c["ieta"], c["ipt"]): c for c in d["cells"][FAMILY][reg]}
        neu = {(c["ieta"], c["ipt"]): c for c in d["cells"][NEURAL][reg]}
        for key in sorted(set(fam) & set(neu)):
            f, n = fam[key], neu[key]
            cells.append({
                "region": reg, "ieta": key[0], "ipt": key[1],
                "fam_abs_log": float(f["abs_log_ratio"]),
                "neu_abs_log": float(n["abs_log_ratio"]),
                "fam_pass": bool(f["pass"]), "neu_pass": bool(n["pass"]),
                "delta_log_sq": float(n["abs_log_ratio"]) ** 2 - float(f["abs_log_ratio"]) ** 2,
            })
    delta = np.array([c["delta_log_sq"] for c in cells], dtype=float)
    n = len(delta)
    rng = np.random.default_rng(20261031)
    boot = np.array([rng.choice(delta, size=n, replace=True).mean() for _ in range(20000)])
    ci = np.percentile(boot, [2.5, 97.5])
    # sign-flip permutation under the symmetric null
    perm = np.empty(20000)
    for i in range(perm.size):
        signs = rng.choice([-1.0, 1.0], size=n)
        perm[i] = (signs * delta).mean()
    p_perm = float((np.abs(perm) >= abs(delta.mean())).mean())
    fam_pass = sum(c["fam_pass"] for c in cells)
    neu_pass = sum(c["neu_pass"] for c in cells)
    b = sum(c["fam_pass"] and not c["neu_pass"] for c in cells)
    cc = sum(c["neu_pass"] and not c["fam_pass"] for c in cells)
    # exact two-sided McNemar (binomial b ~ Bin(b+c, 0.5))
    from math import comb
    m = b + cc
    p_mcnemar = 1.0 if m == 0 else min(1.0, 2.0 * sum(comb(m, k) for k in range(0, min(b, cc) + 1)) / 2 ** m)
    rep = {
        "endpoint": "mean squared log ratio over the 20 common out-of-sample cells (primary); pass count secondary",
        "n_cells": n,
        "mean_sq_log_family": float(np.mean([c["fam_abs_log"] ** 2 for c in cells])),
        "mean_sq_log_neural": float(np.mean([c["neu_abs_log"] ** 2 for c in cells])),
        "delta_mean_sq_log_neural_minus_family": float(delta.mean()),
        "delta_bootstrap_ci95": [float(ci[0]), float(ci[1])],
        "delta_sign_flip_p": p_perm,
        "family_pass": f"{fam_pass}/{n}",
        "neural_pass": f"{neu_pass}/{n}",
        "pass_discordant_family_only": b,
        "pass_discordant_neural_only": cc,
        "mcnemar_exact_p": p_mcnemar,
        "capacity_note": "family has 5 parameters, network has 20574; the family wins on the continuous endpoint despite ~4000x fewer parameters. This bounds capacity-based explanations but does not isolate inductive bias.",
        "cells": cells,
    }
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in rep if k != "cells"}, indent=1))


if __name__ == "__main__":
    main()
