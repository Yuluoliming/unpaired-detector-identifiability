"""Does the anchor width depend on the background polynomial order?

measure_anchor.py uses a quadratic background everywhere. The Upsilon(1S)
window is the one where the choice was already suspected: results/systematics/
budget.json records a linear-versus-quadratic difference of 60-142 MeV, a factor
2.4, but no standalone artifact. This script refits every usable anchor slice
with linear, quadratic and cubic backgrounds, holding the Gaussian core fixed,
and reports the width spread.

Run: python code/ml/anchor_background_order.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))
from measure_anchor import ETA_EDGES, PT_EDGES, REGIONS  # noqa: E402
from otus_core import RESONANCES  # noqa: E402

HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "anchor_background_order.json"


def model(order):
    def f(x, A, mu, sig, *b):
        d = x - 2.0
        poly = sum(b[i] * d ** i for i in range(order + 1))
        return A * np.exp(-0.5 * ((x - mu) / sig) ** 2) + poly
    return f


def fit_order(counts, centers, spec, order):
    lo, hi = spec["fit"]
    m = (centers >= lo) & (centers <= hi)
    x = centers[m].astype(float)
    y = counts[m].astype(float)
    if y.sum() < 500:
        return None
    base = float(np.median(np.sort(y)[: max(3, len(y) // 6)]))
    peak = float(max(y.max() - base, 1.0))
    width_guess = max(0.005, 0.02 * (hi - lo) / 2.0)
    p0 = [peak, float(x[np.argmax(y)]), width_guess] + [base] + [0.0] * order
    bnd = ([0.0, lo, 0.0005] + [0.0] + [-np.inf] * order,
           [np.inf, hi, 0.6] + [np.inf] * (order + 1))
    try:
        popt, pcov = optimize.curve_fit(model(order), x, y, p0=p0, bounds=bnd,
                                        maxfev=200000)
        perr = np.sqrt(np.clip(np.diag(pcov), 0.0, None))
        return {"sigma": float(popt[2]), "sigma_err": float(perr[2]),
                "mu": float(popt[1])}
    except Exception:
        return None


def main() -> int:
    hz = np.load(HISTS)
    rep = {"note": "same Gaussian core, only the background polynomial order changes",
           "regions": {}}
    for region, spec in REGIONS.items():
        h = hz[f"h_{region}"]
        centers = 0.5 * (hz[f"m_edges_{region}"][:-1] + hz[f"m_edges_{region}"][1:])
        slices = {"inclusive": h.sum(axis=(1, 2))}
        for ie in range(len(ETA_EDGES) - 1):
            for ip in range(len(PT_EDGES) - 1):
                slices[f"eta{ie}_pt{ip}"] = h[:, ie, ip]
        rows = []
        for name, counts in slices.items():
            vals = {o: fit_order(counts, centers, spec, o) for o in (1, 2, 3)}
            if not all(vals.values()):
                continue
            s = [vals[o]["sigma"] for o in (1, 2, 3)]
            rows.append({"slice": name, "sigma_MeV": {str(o): s[i] * 1000
                                                      for i, o in enumerate((1, 2, 3))},
                         "mu_GeV": {str(o): vals[o]["mu"] for o in (1, 2, 3)},
                         "max_over_min": max(s) / min(s),
                         "linear_minus_quadratic_MeV": (s[0] - s[1]) * 1000,
                         "cubic_minus_quadratic_MeV": (s[2] - s[1]) * 1000})
        rep["regions"][region] = rows
        if rows:
            spread = [r["max_over_min"] for r in rows]
            print(f"{region:6s} n={len(rows):2d} max/min median {np.median(spread):.3f} "
                  f"range {min(spread):.3f}-{max(spread):.3f}")
            for r in rows:
                if r["slice"] == "inclusive":
                    print(f"  inclusive sigma [MeV] {r['sigma_MeV']} "
                          f"max/min {r['max_over_min']:.3f}")
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
