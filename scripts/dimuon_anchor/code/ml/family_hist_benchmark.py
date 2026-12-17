"""Score the five-parameter family with the same histogram estimator as the network.

The delivered benchmark scores the family with the soft-core width and the
network with a Gaussian+quadratic fit.  This script builds the missing cell of
that 2x2 table: family response -> simulated mass histogram -> the same
fit_peak used on the network's histogram row.  It changes no existing artifact.

Run:
  python code/ml/family_hist_benchmark.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.validate_hist import ANCHOR_FIT, HISTS, MIN_DATA  # noqa: E402
from ml.validate_perbin import ETA_EDGES, PT_EDGES, fit_peak  # noqa: E402
from ml.rochester_baseline import (  # noqa: E402
    F_TAIL, TAIL_K, anchor_bins, masses, truth_binned,
)

BENCH = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "baseline_benchmark.json"
ROCH = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "rochester_baseline.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "family_hist_benchmark.json"
TOL = 0.10


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-data", type=int, default=MIN_DATA,
                    help="minimum data counts per cell; the fixture uses 5000 (default: %(default)s)")
    args = ap.parse_args()
    min_data = int(args.min_data)
    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    roch = json.loads(ROCH.read_text(encoding="utf-8"))["params"]
    p = np.array([roch["a0"], roch["eta_slope"], roch["b_per_GeV"],
                  roch["sigma_eta"], roch["sigma_phi"]], dtype=float)
    hz = np.load(HISTS)
    rng = np.random.default_rng(20261103)
    bins = {r: anchor_bins(r) for r in ("jpsi", "psi2s", "ups1s")}
    tb = {r: truth_binned(r) for r in ("jpsi", "psi2s", "ups1s")}

    rows = {}
    for region in ("jpsi", "psi2s", "ups1s"):
        edges = hz[f"m_edges_{region}"]
        centers = 0.5 * (edges[:-1] + edges[1:])
        m0 = np.sqrt(0.0)  # replaced below
        from otus_core import RESONANCES  # local import keeps script standalone
        m0 = RESONANCES[region].mass
        fit_w = ANCHOR_FIT[region]
        rows[region] = []
        for e in bench["cells"]["roch-full"].get(region, []):
            k = (int(e["ieta"]), int(e["ipt"]))
            if k not in tb[region] or k not in bins[region]:
                continue
            hd = hz[f"h_{region}"][:, k[0], k[1]].astype(np.float64)
            if hd.sum() < min_data:
                continue
            fd = fit_peak(hd, centers, *fit_w, m0)
            if fd is None:
                continue
            m = masses(*tb[region][k], p, rng)
            if m.size < 500:
                continue
            hs = np.histogram(m, bins=edges)[0].astype(np.float64)
            nb = hd.size
            kk = max(3, int(0.15 * nb))
            bkg = float(np.median(np.r_[hd[:kk], hd[-kk:]]))
            signal = fd["A"] * fd["sigma"] * np.sqrt(2 * np.pi) / fd["binw"]
            hs = hs * (signal / max(hs.sum(), 1.0)) + bkg
            fs = fit_peak(hs, centers, *fit_w, m0)
            if fs is None:
                continue
            ratio = float(fs["sigma"] / fd["sigma"])
            rows[region].append({
                "ieta": k[0], "ipt": k[1],
                "sigma_data_MeV": float(fd["sigma"] * 1000),
                "sigma_sim_MeV": float(fs["sigma"] * 1000),
                "ratio": ratio,
                "pass": bool(abs(ratio - 1.0) <= TOL),
                "abs_log_ratio": float(abs(np.log(ratio))),
            })
    oos = [x for r in ("psi2s", "ups1s") for x in rows[r]]
    ins = rows["jpsi"]
    def agg(xx):
        return {"n": len(xx), "n_pass": int(sum(x["pass"] for x in xx)),
                "pass_fraction": float(np.mean([x["pass"] for x in xx])) if xx else float("nan"),
                "median_abs_log": float(np.median([x["abs_log_ratio"] for x in xx])) if xx else float("nan"),
                "mean_log_sq": float(np.mean([x["abs_log_ratio"] ** 2 for x in xx])) if xx else float("nan")}
    rep = {"params": dict(zip(("a0", "eta_slope", "b_per_GeV", "sigma_eta", "sigma_phi"), map(float, p))),
           "tail": {"f": F_TAIL, "k": TAIL_K},
           "estimator": "Gaussian+quadratic fit_peak on both sides, same as network hist row",
           "out_of_sample": agg(oos), "in_sample": agg(ins), "regions": rows}
    OUT.write_text(json.dumps(rep, indent=1, allow_nan=False), encoding="utf-8")
    print("family hist:", rep["out_of_sample"], rep["in_sample"])
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
