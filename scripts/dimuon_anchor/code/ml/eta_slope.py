"""Quantify the |eta| slope of the closure residual.

Both truth routes show a visually obvious |eta| trend (too narrow forward). This
turns "there is a pattern" into a measured slope with an uncertainty, per arm, so
the statement can be made numerically instead of by eye.

Model:  log(sigma_sim / sigma_data) = a + s * |eta|_centre + noise
        with each cell weighted by 1/sigma_total^2, sigma_total from the per-cell
        closure uncertainties where available and 1% otherwise.

A negative slope means the response is too narrow at large |eta|.

Run:  python code/ml/eta_slope.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from measure_anchor import ETA_EDGES, PT_EDGES  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "eta_slope.json"
UNC = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "closure_uncertainties.json"

ARMS = {
    "neural data-truth":  Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "v26_meanlim" / "hist_validation.json",
    "neural prior-truth": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "v29_prior" / "hist_validation.json",
}


def centre(edges, i):
    return 0.5 * (edges[i] + edges[i + 1])


def fit_slope(points):
    """Weighted least squares of log ratio on |eta|; returns slope and its error."""
    x = np.array([p[0] for p in points])
    y = np.array([p[1] for p in points])
    w = np.array([1.0 / p[2] ** 2 for p in points])
    W = w.sum()
    xm = (w * x).sum() / W
    ym = (w * y).sum() / W
    sxx = (w * (x - xm) ** 2).sum()
    sxy = (w * (x - xm) * (y - ym)).sum()
    slope = sxy / sxx
    resid = y - (ym + slope * (x - xm))
    dof = max(len(x) - 2, 1)
    s2 = (w * resid ** 2).sum() / dof
    err = np.sqrt(s2 / sxx)
    return float(slope), float(err), int(len(x))


def main() -> int:
    err = {}
    if UNC.exists():
        u = json.loads(UNC.read_text(encoding="utf-8"))
        err = {(r["region"], r["ieta"], r["ipt"]): r["total"] for r in u["rows"]}

    rep = {}
    print(f"{'arm':22s} {'n':>3s} {'slope per unit |eta|':>22s} {'significance':>13s}")
    for name, path in ARMS.items():
        d = json.loads(path.read_text(encoding="utf-8"))
        pts = []
        for reg, blk in d.get("regions", {}).items():
            for r in blk.get("rows", []):
                k = (reg, r["ieta"], r["ipt"])
                e = err.get(k, 0.01)
                pts.append((centre(ETA_EDGES, r["ieta"]),
                            float(np.log(r["ratio"])), e))
        s, se, n = fit_slope(pts)
        sig = s / se if se else float("nan")
        rep[name] = {"n": n, "slope": s, "slope_err": se, "significance": sig,
                     "percent_per_unit_eta": (np.exp(s) - 1) * 100}
        print(f"{name:22s} {n:3d} {s:+.4f} +/- {se:.4f}   {sig:+.1f} sigma")

    # the two arms' slopes are consistent within errors?
    a, b = list(rep.values())
    if a and b:
        diff = a["slope"] - b["slope"]
        dse = np.hypot(a["slope_err"], b["slope_err"])
        rep["difference"] = {"slope_diff": diff, "err": dse, "significance": diff / dse}
        print(f"\n  slope difference between the two truth routes: "
              f"{diff:+.4f} +/- {dse:.4f}  ({diff/dse:+.1f} sigma)")

    rep["reading"] = ("a negative slope means the simulated width is too narrow at large "
                      "|eta|. If the two truth routes give consistent slopes, the residual "
                      "is a property of the response rather than of the truth construction.")
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
