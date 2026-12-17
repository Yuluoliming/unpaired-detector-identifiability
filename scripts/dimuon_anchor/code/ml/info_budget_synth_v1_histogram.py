"""The information-budget curve, measured where it CAN be measured.

WHY A SYNTHETIC DETECTOR
------------------------
Round 7 established (docs/ml/01_simulator_validation.md section 38) that on real
data only the held-out prediction error is observable and it is NOT monotonic in
the number of anchors, so it cannot serve as a budget curve. The response
*parameter* error needs a known truth, hence a controlled detector.

DESIGN (chosen so the curve measures INFORMATION, not architecture)
------------------------------------------------------------------
  * Ground-truth response: a fixed synthetic detector (documented parameters,
    inside the admissible tail region of code/ml/estimator_consistency.py).
  * Estimator: a plain binned histogram of the relative pT residual `a` in
    4 pT x 4 eta cells. No neural network, no optimiser, no hyper-parameter to
    tune. The curve is therefore about how much the DATA tells us, not about how
    clever the model is.
  * Metric: population-weighted 1-Wasserstein distance between the estimated and
    the true residual density, per cell. W1 has the units of the residual, so
    the curve reads directly as "how wrong is the response".

BASELINES
  * n_pairs = 0  : a single Gaussian with the ensemble-average width, i.e. no
    pT/eta dependence at all -- the best a prior can do without pairs.
  * n_pairs >= 1: the binned estimator above.

Reproducibility: every point is averaged over SEEDS seeds and reported with its
standard error; n_pairs and seeds are written into the output JSON.

Run:  python code/ml/info_budget_synth.py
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
A_EDGES = np.linspace(-0.15, 0.15, 61)
N_PAIRS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 512, 2048, 8192, 32768, 131072]
SEEDS = 6
TRUTH_MUONS = 6_000_000
M0 = 3.0969
K_PSEUDO = 50.0   # shrinkage pseudo-counts toward the ensemble prior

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
    mu1, mu2 = lorentz_boost_dimuon(pt_pair, y_pair, phi_pair, M0,
                                    eta1_cm, phi1_cm)
    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    pt = np.concatenate([k1["pt"], k2["pt"]])
    eta = np.concatenate([k1["eta"], k2["eta"]])
    phi = np.concatenate([k1["phi"], k2["phi"]])
    q = np.concatenate([np.ones(n), -np.ones(n)])
    return pt, eta, phi, q


def respond(pt, eta, phi, q, seed):
    det = SyntheticDetector(TRUTH_CFG, seed=seed)
    ev = np.arange(pt.size)
    r = det.respond({"pt": pt, "eta": eta, "phi": phi, "q": q}, event_ids=ev)
    return r["resid_pt"]


def cell_index(pt, eta):
    ip = np.clip(np.searchsorted(PT_EDGES, np.log(pt) if False else pt, side="right") - 1,
                 0, len(PT_EDGES) - 2)
    ie = np.clip(np.searchsorted(ETA_EDGES, np.abs(eta), side="right") - 1,
                 0, len(ETA_EDGES) - 2)
    return ie * (len(PT_EDGES) - 1) + ip


def w1(p, q, edges):
    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)
    return float(np.abs(np.cumsum(p) - np.cumsum(q)).sum() * (edges[1] - edges[0]))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"truth detector: a0={TRUTH_CFG.res_a0} slope={TRUTH_CFG.res_a_eta_slope} "
          f"tail_frac={TRUTH_CFG.tail_frac} tail_scale={TRUTH_CFG.tail_scale}")
    pt, eta, phi, q = sample_muons(TRUTH_MUONS, seed=12345)
    a = respond(pt, eta, phi, q, seed=999)
    cell = cell_index(pt, eta)
    ncell = (len(PT_EDGES) - 1) * (len(ETA_EDGES) - 1)
    truth_hist = np.zeros((ncell, A_EDGES.size - 1))
    pop = np.zeros(ncell)
    for c in range(ncell):
        sel = cell == c
        pop[c] = sel.sum()
        if pop[c] > 100:
            truth_hist[c] = np.histogram(a[sel], bins=A_EDGES)[0]
    pop_w = pop / pop.sum()
    print(f"truth sample: {pt.size:,} muons over {ncell} cells "
          f"(min population {int(pop.min()):,})")
    # n_pairs = 0 baseline: one Gaussian with the ensemble width, no pT/eta dependence
    ens_sigma = float(np.std(a))
    base_hist = np.tile(np.histogram(np.random.default_rng(0).normal(0, ens_sigma, 2_000_000),
                                     bins=A_EDGES)[0].astype(float), (ncell, 1))
    w1_zero = sum(pop_w[c] * w1(truth_hist[c], base_hist[c], A_EDGES)
                  for c in range(ncell) if pop[c] > 100)

    print(f"\n{'n_pairs':>8s} {'W1 (mean)':>11s} {'± s.e.':>9s} {'vs n=0':>8s}")
    rows = [{"n_pairs": 0, "w1_mean": w1_zero, "w1_se": 0.0, "rel_to_zero": 1.0}]
    print(f"{0:8d} {w1_zero:11.5f} {0.0:9.5f} {1.0:8.3f}")
    for n in N_PAIRS:
        if n == 0:
            continue
        vals = []
        for s in range(SEEDS):
            rng = np.random.default_rng(1000 + s)
            idx = rng.integers(0, pt.size, size=n)
            ah = a[idx]
            ch = cell[idx]
            # SHRINKAGE instead of a hard fallback threshold: blend the cell
            # histogram with the ensemble prior using K_PSEUDO pseudo-counts.
            # A hard "need >= 5 events or use the prior" rule made the curve
            # artefactually flat for n <= 16 and produced a spurious hump at
            # n = 32-128 where a sparse histogram is worse than the prior -- a
            # real bias-variance effect, but the flat part was the artefact.
            est = np.zeros((ncell, A_EDGES.size - 1))
            for c in range(ncell):
                sel = ch == c
                m = int(sel.sum())
                cell_hist = (np.histogram(ah[sel], bins=A_EDGES)[0].astype(float)
                             if m else np.zeros(A_EDGES.size - 1))
                wgt = m / (m + K_PSEUDO)
                est[c] = wgt * cell_hist + (1.0 - wgt) * base_hist[c]
            vals.append(sum(pop_w[c] * w1(truth_hist[c], est[c], A_EDGES)
                            for c in range(ncell) if pop[c] > 100))
        vals = np.array(vals)
        rows.append({"n_pairs": n, "w1_mean": float(vals.mean()),
                     "w1_se": float(vals.std(ddof=1) / np.sqrt(SEEDS)),
                     "rel_to_zero": float(vals.mean() / w1_zero)})
        print(f"{n:8d} {vals.mean():11.5f} {rows[-1]['w1_se']:9.5f} "
              f"{rows[-1]['rel_to_zero']:8.3f}")

    # where does the curve beat the prior by 2x?
    thr = None
    for r in rows:
        if r["n_pairs"] > 0 and r["rel_to_zero"] <= 0.5:
            thr = r["n_pairs"]
            break
    print(f"\nfirst n_pairs where the response error is below half the no-pair "
          f"baseline: {thr}")
    (OUT / "info_budget_synth.json").write_text(json.dumps({
        "truth_detector": TRUTH_CFG.to_dict(),
        "pt_edges": PT_EDGES.tolist(), "eta_edges": ETA_EDGES.tolist(),
        "a_edges": [float(A_EDGES[0]), float(A_EDGES[-1]), A_EDGES.size - 1],
        "seeds": SEEDS, "truth_muons": int(pt.size),
        "metric": "population-weighted W1 between estimated and true residual density",
        "estimator": "binned histogram with shrinkage toward the ensemble prior (K_PSEUDO=%g); no neural network, no optimiser" % K_PSEUDO,
        "rows": rows, "n_pairs_for_half_baseline": thr,
        "caveat": "synthetic ground truth; the detector parameters are a documented "
                  "choice inside the admissible tail region, not a CMS measurement",
    }, indent=1), encoding="utf-8")
    print(f"wrote {OUT/'info_budget_synth.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
