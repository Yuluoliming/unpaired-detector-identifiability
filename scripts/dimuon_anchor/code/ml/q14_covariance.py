"""Q14: seed covariance and bootstrap of the 2-sigma closure count.

q14_error_budget.py combines the six-seed per-cell scatter in quadrature with the
base anchor/truth/tail terms.  That ignores correlations between cells.  This
script (a) forms the 36x6 seed matrix, (b) reports its dominant modes, (c)
bootstraps seeds to get the uncertainty on the 2-sigma count, and (d) computes a
global chi-square of the delivered deviation vector against the seed covariance
plus the diagonal base variance.  It does not retrain anything.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_uncertainties.json"
Q14 = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/q14_error_budget.json"
SEEDS = ["v26_meanlim", "v26_seed1", "v26_seed2",
         "v30_seed3", "v30_seed4", "v30_seed5"]
OUT = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/q14_covariance.json"


def load_seed(name):
    d = json.loads((ROOT / f"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/{name}/hist_validation.json").read_text())
    out = {}
    for reg, block in d["regions"].items():
        for row in block.get("rows", []):
            if row.get("ratio") is None or not np.isfinite(row["ratio"]):
                continue
            out[(reg, row["ieta"], row["ipt"])] = float(row["ratio"])
    return out


def main() -> int:
    base = json.loads(BASE.read_text())
    q14 = json.loads(Q14.read_text())
    rows = base["rows"]
    maps = [load_seed(s) for s in SEEDS]
    keys = [(r["region"], r["ieta"], r["ipt"]) for r in rows]
    X = np.array([[m[k] for m in maps] for k in keys], dtype=float)  # 36 x 6
    base_var = np.array([r["stat_anchor"] ** 2 + r["stat_truth"] ** 2
                         + r["tail"] ** 2 + 0.02 ** 2 for r in rows])
    S = np.cov(X, rowvar=False, ddof=1)  # 6 x 6 across seeds
    # low-rank cell covariance implied by seed modes: Xc = X - mean
    Xc = X - X.mean(axis=1, keepdims=True)
    C_seed = Xc @ Xc.T / (X.shape[1] - 1)
    evals, evecs = np.linalg.eigh(C_seed)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    top = []
    for i in range(3):
        v = evecs[:, i]
        j = int(np.argmax(np.abs(v)))
        top.append({"mode": i + 1, "variance": float(evals[i]),
                    "fraction": float(evals[i] / evals.sum()),
                    "loads_most": {"region": keys[j][0], "ieta": keys[j][1],
                                   "ipt": keys[j][2],
                                   "weight": float(v[j])}})
    # bootstrap seeds: resample the six seed maps with replacement
    rng = np.random.default_rng(20261101)
    counts = []
    for _ in range(2000):
        pick = rng.integers(0, X.shape[1], size=X.shape[1])
        sd = X[:, pick].std(axis=1, ddof=1)
        tot = np.sqrt(base_var + sd ** 2)
        dev = np.array([abs(r["ratio"] - 1.0) for r in rows])
        counts.append(int((dev <= 2 * tot).sum()))
    counts = np.array(counts)
    # global chi-square with seed covariance + diagonal base variance
    C = C_seed + np.diag(base_var)
    Cinv = np.linalg.inv(C)
    dev = np.array([r["ratio"] - 1.0 for r in rows])
    chi2 = float(dev @ Cinv @ dev)
    # effective dof: trace(C)^2 / trace(C^2) (Satterthwaite)
    dof = float(np.trace(C) ** 2 / np.trace(C @ C))
    rep = {
        "n_slices": len(rows),
        "seeds": SEEDS,
        "seed_matrix_shape": list(X.shape),
        "top_seed_modes": top,
        "bootstrap_2sigma_count": {
            "median": int(np.median(counts)),
            "q16": int(np.percentile(counts, 16)),
            "q84": int(np.percentile(counts, 84)),
            "min": int(counts.min()), "max": int(counts.max()),
            "n_bootstrap": int(counts.size),
        },
        "q14_reported_2sigma": q14.get("pass_2sigma"),
        "global_chi2": chi2,
        "effective_dof": dof,
        "chi2_over_dof": float(chi2 / dof),
        "caution": ("C_seed has rank <= 5 (six seeds), so the global chi-square is "
                    "dominated by the diagonal base variance; it is a consistency "
                    "diagnostic, not a full covariance budget."),
    }
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in rep if k != "top_seed_modes"}, indent=1))
    print("modes", top)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
