"""The information-budget curve with a LOW-DIMENSIONAL, verified estimator.

WHY THE ESTIMATOR HAD TO CHANGE (twice)
---------------------------------------
v1 (kept as info_budget_synth_v1_histogram.py) used a 61-bin histogram per cell.
The curve then measured the estimator's data hunger, not the information
content -- exactly the architecture contamination the design was meant to avoid.
Adding shrinkage removed an artefact but kept the same problem.

v3 (this file) estimates only TWO numbers per kinematic cell:
    sigma_core(cell) -- residual pT width, via the verified windowed estimator
                        with the analytic de-bias (returns a known Gaussian sigma
                        to 0.2% over 10-164 MeV; code/ml/test_sigma_estimators.py)
    f_tail(cell)     -- fraction of muons beyond 3 sigma_core
so the response family has 16 cells x 2 = 32 parameters. The curve then answers
"how many paired events are needed to know a 32-parameter response", which is
the question, instead of "how many are needed to fill 976 histogram bins".

Baseline n_pairs = 0: every cell uses the ensemble width and tail fraction, i.e.
no pT/eta dependence -- the best a prior can do without pairs.

Run:  python code/ml/info_budget_curve.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import DetectorConfig, SyntheticDetector  # noqa: E402
from otus_core.physics import kin_from_muons, lorentz_boost_dimuon  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
PT_EDGES = np.array([1.5, 3.0, 6.0, 12.0, 60.0])
ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
N_CELL = (len(PT_EDGES) - 1) * (len(ETA_EDGES) - 1)
N_PAIRS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 65536]
SEEDS = 8
TRUTH_MUONS = 6_000_000
M0 = 3.0969
TAIL_NSIG = 3.0

TRUTH_CFG = DetectorConfig(res_a0=0.020, res_a_eta_slope=0.30, res_b=1.0e-4,
                           tail_frac=0.06, tail_scale=2.5,
                           sigma_eta=2.0e-4, sigma_phi=3.0e-4)


def sample_muons(n, seed):
    rng = np.random.default_rng(seed)
    pt_pair = rng.uniform(0.0, 40.0, n)
    y_pair = rng.uniform(-2.4, 2.4, n)
    phi_pair = rng.uniform(-np.pi, np.pi, n)
    cos_t = rng.uniform(-1.0, 1.0, n)
    eta1_cm = -np.log(np.tan(0.5 * np.arccos(cos_t)))
    phi1_cm = rng.uniform(-np.pi, np.pi, n)
    mu1, mu2 = lorentz_boost_dimuon(pt_pair, y_pair, phi_pair, M0, eta1_cm, phi1_cm)
    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    pt = np.concatenate([k1["pt"], k2["pt"]])
    eta = np.concatenate([k1["eta"], k2["eta"]])
    phi = np.concatenate([k1["phi"], k2["phi"]])
    q = np.concatenate([np.ones(n), -np.ones(n)])
    return pt, eta, phi, q


def respond(pt, eta, phi, q, seed):
    det = SyntheticDetector(TRUTH_CFG, seed=seed)
    return det.respond({"pt": pt, "eta": eta, "phi": phi, "q": q},
                       event_ids=np.arange(pt.size))["resid_pt"]


def cell_index(pt, eta):
    ip = np.clip(np.searchsorted(PT_EDGES, pt, side="right") - 1, 0, len(PT_EDGES) - 2)
    ie = np.clip(np.searchsorted(ETA_EDGES, np.abs(eta), side="right") - 1,
                 0, len(ETA_EDGES) - 2)
    return ie * (len(PT_EDGES) - 1) + ip


def core_sigma(a):
    """Verified windowed core width with analytic de-bias."""
    a = np.asarray(a, dtype=np.float64)
    if a.size < 4:
        return float("nan")
    h = max(3.0 * float(np.std(a)), 1e-4)
    w = np.exp(-0.5 * (a / h) ** 2)
    wsum = w.sum()
    mu = (w * a).sum() / wsum
    var = (w * (a - mu) ** 2).sum() / wsum
    if var >= h * h:
        return float(np.std(a))
    return float(np.sqrt(var * h * h / (h * h - var)))


def tail_frac(a, sigma):
    if not np.isfinite(sigma) or sigma <= 0:
        return float("nan")
    return float(np.mean(np.abs(a) > TAIL_NSIG * sigma))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"truth detector: a0={TRUTH_CFG.res_a0} slope={TRUTH_CFG.res_a_eta_slope} "
          f"tail_frac={TRUTH_CFG.tail_frac} tail_scale={TRUTH_CFG.tail_scale}")
    print(f"response family: {N_CELL} cells x 2 parameters = {2*N_CELL} numbers")

    pt, eta, phi, q = sample_muons(TRUTH_MUONS, seed=12345)
    a = respond(pt, eta, phi, q, seed=999)
    cell = cell_index(pt, eta)
    sig_true = np.full(N_CELL, np.nan)
    tf_true = np.full(N_CELL, np.nan)
    pop = np.zeros(N_CELL)
    for c in range(N_CELL):
        sel = cell == c
        pop[c] = sel.sum()
        sig_true[c] = core_sigma(a[sel])
        tf_true[c] = tail_frac(a[sel], sig_true[c])
    pop_w = pop / pop.sum()
    ens_sig = core_sigma(a)
    ens_tf = tail_frac(a, ens_sig)
    print(f"truth: {pt.size:,} muons; cell sigma range "
          f"{np.nanmin(sig_true):.4f}-{np.nanmax(sig_true):.4f}; "
          f"cell f_tail {np.nanmin(tf_true):.3f}-{np.nanmax(tf_true):.3f}; "
          f"ensemble sigma {ens_sig:.4f}")

    def errs(sig_hat, tf_hat):
        rel = np.abs(sig_hat / sig_true - 1.0)
        dtf = np.abs(tf_hat - tf_true)
        return (float(np.nansum(pop_w * rel)), float(np.nansum(pop_w * dtf)))

    base = errs(np.full(N_CELL, ens_sig), np.full(N_CELL, ens_tf))
    print(f"\nno-pair baseline: |dsigma/sigma| = {base[0]:.5f}, "
          f"|df_tail| = {base[1]:.5f}\n")
    print(f"{'n_pairs':>8s} {'|dsig/sig|':>11s} {'+-':>8s} {'|df_tail|':>10s} "
          f"{'+-':>8s} {'sig/baseline':>13s}")
    rows = [{"n_pairs": 0, "rel_sigma_err": base[0], "rel_sigma_se": 0.0,
             "tail_err": base[1], "tail_se": 0.0, "sigma_rel_to_zero": 1.0}]
    print(f"{0:8d} {base[0]:11.5f} {0.0:8.5f} {base[1]:10.5f} {0.0:8.5f} {1.0:13.3f}")

    for n in N_PAIRS:
        if n == 0:
            continue
        rs, rt = [], []
        for s in range(SEEDS):
            rng = np.random.default_rng(7000 + s)
            idx = rng.integers(0, pt.size, size=n)
            ah, ch = a[idx], cell[idx]
            # Cells with too few pairs FALL BACK TO THE PRIOR. Dropping them
            # (leaving NaN and using nansum) averages the error only over the
            # well populated cells, which is a selection bias: that artefact
            # made n = 64 look better than n = 128.
            sh = np.full(N_CELL, ens_sig)
            th = np.full(N_CELL, ens_tf)
            for c in range(N_CELL):
                sel = ch == c
                if sel.sum() >= 8:
                    sh[c] = core_sigma(ah[sel])
                    th[c] = tail_frac(ah[sel], sh[c])
            e = errs(sh, th)
            rs.append(e[0]); rt.append(e[1])
        if not rs:
            continue
        rs = np.array(rs); rt = np.array(rt)
        rows.append({"n_pairs": n, "rel_sigma_err": float(rs.mean()),
                     "rel_sigma_se": float(rs.std(ddof=1) / np.sqrt(rs.size)),
                     "tail_err": float(rt.mean()),
                     "tail_se": float(rt.std(ddof=1) / np.sqrt(rt.size)),
                     "sigma_rel_to_zero": float(rs.mean() / base[0])})
        print(f"{n:8d} {rs.mean():11.5f} {rows[-1]['rel_sigma_se']:8.5f} "
              f"{rt.mean():10.5f} {rows[-1]['tail_se']:8.5f} "
              f"{rows[-1]['sigma_rel_to_zero']:13.3f}")

    def first_below(frac):
        for r in rows:
            if r["n_pairs"] > 0 and r["sigma_rel_to_zero"] <= frac:
                return r["n_pairs"]
        return None

    half, tenth = first_below(0.5), first_below(0.1)
    print(f"\nwidth error below half the no-pair baseline at n_pairs = {half}")
    print(f"width error below one tenth of the baseline at n_pairs = {tenth}")
    frac = [r for r in rows if r["n_pairs"] > 0]
    if frac:
        best = min(frac, key=lambda r: r["rel_sigma_err"])
        print(f"best achievable width error in this sweep: {best['rel_sigma_err']:.5f} "
              f"at n_pairs = {best['n_pairs']}")

    (OUT / "info_budget_curve.json").write_text(json.dumps({
        "truth_detector": TRUTH_CFG.to_dict(),
        "response_family": f"{N_CELL} cells x (core sigma, tail fraction) "
                           f"= {2*N_CELL} parameters",
        "pt_edges": PT_EDGES.tolist(), "eta_edges": ETA_EDGES.tolist(),
        "tail_threshold_sigma": TAIL_NSIG, "seeds": SEEDS,
        "truth_muons": int(pt.size), "ensemble_sigma": ens_sig,
        "ensemble_tail_frac": ens_tf,
        "cell_sigma_true": sig_true.tolist(), "cell_tail_true": tf_true.tolist(),
        "rows": rows, "n_pairs_for_half_baseline": half,
        "n_pairs_for_tenth_baseline": tenth,
        "caveat": "synthetic ground truth; detector parameters are a documented "
                  "choice inside the admissible tail region, not a CMS measurement",
    }, indent=1), encoding="utf-8")
    print(f"wrote {OUT/'info_budget_curve.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
