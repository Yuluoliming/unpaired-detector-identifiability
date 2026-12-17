"""Bound the event-level common-mode scale fluctuation from pair-level data.

The model samples each muon independently, so it has no event-level common mode: a
common scale shift that moves BOTH muons of an event the same way. Such a shift is
a real detector effect (alignment, magnetic field) and it enters the dimuon mass
differently from an independent error -- the mass scales with the common factor,
so it contributes to the RELATIVE width additively, while multiple scattering
contributes as 1/pT.

That difference is what makes a measurement possible from pair-level data alone:

    sigma_m/mu (pT) = sqrt( sigma_cm^2 + (a/pT)^2 )

Fitting this to the per-cell widths returns sigma_cm as the high-pT floor, with an
uncertainty. It is a bound on the common mode, not a per-event measurement, and it
is the strongest statement this data set supports.

Run:  python code/ml/common_mode_bound.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from measure_anchor import ETA_EDGES, PT_EDGES  # noqa: E402

SUM = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "common_mode_bound.json"


def collect():
    summ = json.loads(SUM.read_text(encoding="utf-8"))
    pts = []
    for reg in ("jpsi", "psi2s", "ups1s"):
        for s in summ["regions"][reg]["slices"]:
            f = s.get("fit")
            if not s.get("usable") or not f or not f.get("sigma_err"):
                continue
            apt = 0.5 * (s["apt"][0] + s["apt"][1])
            pts.append((apt, f["sigma"] / f["mu"], f["sigma_err"] / f["mu"], reg))
    return pts


def model(p, step):
    sigma_cm, a = p
    return np.sqrt(sigma_cm**2 + (a / np.maximum(step, 1e-6)) ** 2)


def main() -> int:
    pts = collect()
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    e = np.array([p[2] for p in pts])
    print(f"{len(pts)} cells with a usable width and error")
    print(f"  relative width: {y.min()*100:.3f}% - {y.max()*100:.3f}%")
    print(f"  pair pT: {x.min():.1f} - {x.max():.1f} GeV")

    def chi2(p):
        if p[0] < 0 or p[1] < 0:
            return 1e12
        return float(np.sum(((y - model(p, x)) / e) ** 2))

    best = None
    for start in ([0.005, 0.15], [0.008, 0.1], [0.002, 0.2], [0.009, 0.05]):
        r = optimize.minimize(chi2, start, method="Nelder-Mead",
                              options={"maxiter": 20000, "xatol": 1e-10, "fatol": 1e-12})
        if best is None or r.fun < best.fun:
            best = r
    sigma_cm, a = best.x
    ndof = max(len(x) - 2, 1)
    chi2_ndf = best.fun / ndof
    # 1-sigma from the curvature of chi2
    h = max(sigma_cm * 0.05, 1e-6)
    d2 = (chi2([sigma_cm + h, a]) - 2 * chi2([sigma_cm, a]) + chi2([sigma_cm - h, a])) / h**2
    err = float(np.sqrt(2.0 / d2)) if d2 > 0 else float("nan")

    print(f"\n  fit sigma_m/mu = sqrt(sigma_cm^2 + (a/pT)^2)")
    print(f"    sigma_cm = {sigma_cm*100:.3f}% +/- {err*100:.3f}%")
    print(f"    a        = {a*100:.3f}% GeV")
    print(f"    chi2/ndof = {chi2_ndf:.2f}  ({ndof} dof)")
    # the naive bound: the smallest observed relative width is itself a floor
    floor = y.min()
    print(f"\n  the smallest observed relative width is {floor*100:.3f}% "
          f"({pts[int(np.argmin(y))][3]}), a model-independent ceiling on the floor")

    sig = sigma_cm / max(err, 1e-12)
    rep = {"n_cells": len(pts), "model": "sigma_m/mu = sqrt(sigma_cm^2+(a/pT)^2)",
           "sigma_cm": float(sigma_cm), "sigma_cm_err": err,
           "a_pct_gev": float(a * 100), "chi2_ndf": float(chi2_ndf), "dof": int(ndof),
           "significance": float(sig),
           "smallest_observed_rel_width": float(floor),
           "verdict": (f"the event-level common mode is bounded to "
                       f"{sigma_cm*100:.2f}% +/- {err*100:.2f}% (relative). "
                       f"It is consistent with zero at {sig:.1f} sigma"
                       if sig < 2 else
                       f"the event-level common mode is {sigma_cm*100:.2f}% +/- {err*100:.2f}%, "
                       f"detected at {sig:.1f} sigma"),
           "note": ("this is a bound from the pT dependence of the relative mass width, not a "
                    "per-event measurement; the model samples muons independently so a "
                    "non-zero sigma_cm is a known misspecification, now bounded")}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\n  {rep['verdict']}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
