"""Full-shape benchmark targets and a Rochester-family fit to them.

The width benchmark compares one number per cell (the core sigma). A generation
benchmark has to compare the whole line shape. This module builds a shape target
from the raw anchor histograms without subtracting the background: the expected
distribution is a mixture of the model's signal shape and the measured flat
background, and the data are the raw counts. Nothing is removed, so the data's
own tails are not distorted.

Shape bins are in units of the fitted core sigma, so cells with different
resolution are compared on the same footing. The first and last bins are the
wide parts of the anchor histogram window outside +/-3 sigma; the inner ten
bins are the signal-dominated core. Both data and simulation are normalised
inside the window.

Run:
  python code/ml/shape_benchmark.py --fit-rochester
  python code/ml/shape_benchmark.py --eval-rochester
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from measure_anchor import ETA_EDGES, PT_EDGES  # noqa: E402
from ml.fit_anchors_v2 import TruthMixture  # noqa: E402
from otus_core import RESONANCES  # noqa: E402

SUMMARY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "shape_benchmark.json"

# shape bin edges in units of the fitted core sigma
Z_EDGES = np.array([-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
# the 12 delivered training cells
FIT_CELLS = [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3),
             (2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (3, 3)]
F_TAIL = 0.06
TAIL_K = 1.5


def _bin_index(v, edges, n):
    return int(np.clip(np.searchsorted(edges, v, side="right") - 1, 0, n - 1))


def load_targets(region):
    """Raw-histogram shape targets for every usable cell of a region."""
    summ = json.loads(SUMMARY.read_text(encoding="utf-8"))
    z = np.load(HISTS)
    edges = z[f"m_edges_{region}"]
    centres = 0.5 * (edges[:-1] + edges[1:])
    width = float(edges[-1] - edges[0])
    out = {}
    for s in summ["regions"][region]["slices"]:
        if not s.get("usable") or "fit" not in s or "sideband" not in s:
            continue
        mu = float(s["fit"]["mu"])
        sigma = float(s["fit"]["sigma"])
        ie = _bin_index(0.5 * (s["abseta"][0] + s["abseta"][1]), ETA_EDGES, len(ETA_EDGES) - 1)
        ip = _bin_index(0.5 * (s["apt"][0] + s["apt"][1]), PT_EDGES, len(PT_EDGES) - 1)
        counts = z[f"h_{region}"][:, ie, ip].astype(float)
        total = float(counts.sum())
        if total <= 0:
            continue
        bkg_per_bin = float(s["sideband"]["bkg_per_bin"])
        bkg_total = bkg_per_bin * counts.size
        f_sig = max(0.0, 1.0 - bkg_total / total)
        # mass edges of the shape bins, clipped to the histogram window
        mass_edges = np.concatenate(([edges[0]], np.clip(mu + Z_EDGES * sigma, edges[0], edges[-1]), [edges[-1]]))
        if np.any(np.diff(mass_edges) <= 0):
            continue
        h = np.histogram(centres, bins=mass_edges, weights=counts)[0]
        data_frac = h / h.sum()
        wfrac = np.diff(mass_edges) / width
        wfrac = wfrac / wfrac.sum()
        out[(region, ie, ip)] = {
            "region": region, "ieta": ie, "ipt": ip,
            "mu": mu, "sigma": sigma,
            "z_lo": float((edges[0] - mu) / sigma),
            "z_hi": float((edges[-1] - mu) / sigma),
            "n_data": total, "bkg_per_bin": bkg_per_bin,
            "f_sig": float(f_sig),
            "mass_edges": mass_edges.tolist(),
            "data_frac": data_frac.tolist(),
            "bkg_frac": wfrac.tolist(),
            "counts": h.tolist(),
        }
    return out


def sim_fracs(masses, cell):
    h = np.histogram(masses, bins=np.asarray(cell["mass_edges"]))[0].astype(float)
    if h.sum() <= 0:
        return None
    return h / h.sum()


def expected_fracs(sim_frac, cell):
    f = cell["f_sig"]
    return f * sim_frac + (1.0 - f) * np.asarray(cell["bkg_frac"])


def cell_loss(sim_frac, cell):
    if sim_frac is None:
        return None
    e = expected_fracs(sim_frac, cell)
    d = np.asarray(cell["data_frac"])
    return float(np.mean((e - d) ** 2)), float(np.max(np.abs(e - d)))


def rochester_masses(pt1, eta1, phi1, pt2, eta2, phi2, p, rng):
    a0, slope, b, s_e, s_p = p
    MU2 = 0.1056583755 ** 2
    out = []
    for pt, eta, phi in ((pt1, eta1, phi1), (pt2, eta2, phi2)):
        sig = np.sqrt((a0 * (1.0 + slope * eta * eta)) ** 2 + (b * pt) ** 2)
        core = rng.normal(0.0, 1.0, size=pt.size)
        tail = rng.normal(0.0, 1.0, size=pt.size)
        pick = rng.random(pt.size) < F_TAIL
        eps = np.where(pick, TAIL_K * sig * tail, sig * core)
        out.append((pt * (1.0 + eps),
                    eta + rng.normal(0.0, s_e, size=pt.size),
                    phi + rng.normal(0.0, s_p, size=pt.size)))
    (p1, e1, f1), (p2, e2, f2) = out
    px1 = p1 * np.cos(f1); py1 = p1 * np.sin(f1); pz1 = p1 * np.sinh(e1)
    px2 = p2 * np.cos(f2); py2 = p2 * np.sin(f2); pz2 = p2 * np.sinh(e2)
    E1 = np.sqrt(px1 ** 2 + py1 ** 2 + pz1 ** 2 + MU2)
    E2 = np.sqrt(px2 ** 2 + py2 ** 2 + pz2 ** 2 + MU2)
    m2 = (E1 + E2) ** 2 - (px1 + px2) ** 2 - (py1 + py2) ** 2 - (pz1 + pz2) ** 2
    return np.sqrt(np.clip(m2, 1e-8, None))


def rochester_cells(region, pt1, eta1, phi1, pt2, eta2, phi2, p, seed=11, truth=None):
    """Apply the response, bin by RECO kinematics, return masses per cell."""
    rng = np.random.default_rng(seed)
    m = rochester_masses(pt1, eta1, phi1, pt2, eta2, phi2, p, rng)
    if truth is None:
        # recompute the reco kinematics for the bin assignment
        rr = rochester_masses.__wrapped__ if hasattr(rochester_masses, "__wrapped__") else None
    # the function above only returns mass; rebuild reco kinematics here
    rng = np.random.default_rng(seed)
    a0, slope, b, s_e, s_p = p
    reco = []
    for pt, eta, phi in ((pt1, eta1, phi1), (pt2, eta2, phi2)):
        sig = np.sqrt((a0 * (1.0 + slope * eta * eta)) ** 2 + (b * pt) ** 2)
        core = rng.normal(0.0, 1.0, size=pt.size)
        tail = rng.normal(0.0, 1.0, size=pt.size)
        pick = rng.random(pt.size) < F_TAIL
        eps = np.where(pick, TAIL_K * sig * tail, sig * core)
        reco.append((pt * (1.0 + eps),
                     eta + rng.normal(0.0, s_e, size=pt.size),
                     phi + rng.normal(0.0, s_p, size=pt.size)))
    (p1r, e1r, f1r), (p2r, e2r, f2r) = reco
    abseta = 0.5 * (np.abs(e1r) + np.abs(e2r))
    apt = 0.5 * (p1r + p2r)
    ie = np.clip(np.searchsorted(ETA_EDGES, abseta, side="right") - 1, 0, len(ETA_EDGES) - 2)
    ip = np.clip(np.searchsorted(PT_EDGES, apt, side="right") - 1, 0, len(PT_EDGES) - 2)
    out = {}
    for i, j in set(zip(ie.tolist(), ip.tolist())):
        sel = (ie == i) & (ip == j)
        out[(region, i, j)] = m[sel]
    return out


def load_truth(region, n):
    tm = TruthMixture(region, n, 0, "cpu")
    return (tm.pt1.numpy(), tm.eta1.numpy(), tm.phi1.numpy(),
            tm.pt2.numpy(), tm.eta2.numpy(), tm.phi2.numpy())


def fit_rochester(n_truth=200_000, maxiter=600):
    targets = load_targets("jpsi")
    fit = {k: v for k, v in targets.items() if (k[1], k[2]) in FIT_CELLS}
    print(f"J/psi shape targets: {len(targets)}, fit cells: {len(fit)}")
    truth = load_truth("jpsi", n_truth)

    def obj(p):
        if p[0] <= 0 or p[2] <= 0 or p[3] < 0 or p[4] < 0:
            return 1e6
        cells = rochester_cells("jpsi", *truth, p, seed=11)
        tot = 0.0
        used = 0
        for k, cell in fit.items():
            if k not in cells:
                continue
            sf = sim_fracs(cells[k], cell)
            r = cell_loss(sf, cell)
            if r is None:
                continue
            tot += r[0]; used += 1
        return tot / max(used, 1) + 1e-6 * (p[3] + p[4])

    x0 = np.array([0.0091331419, 0.4060234, 0.000340395, 0.000325208, 1.31102e-05])
    print("start:", " ".join(f"{v:.4g}" for v in x0))
    best = None
    for scale in (np.ones(5), np.array([1.3, 0.7, 0.7, 1.0, 1.0]), np.array([0.7, 1.5, 1.5, 1.0, 1.0])):
        r = optimize.minimize(obj, x0 * scale, method="Nelder-Mead",
                              options={"maxiter": maxiter, "xatol": 1e-7, "fatol": 1e-10})
        print(f"  trial start {np.round(x0*scale,5)} -> loss {r.fun:.6e} nit {r.nit}")
        if best is None or r.fun < best.fun:
            best = r
    names = ("a0", "eta_slope", "b_per_GeV", "sigma_eta", "sigma_phi")
    p = best.x
    print("fitted:", ", ".join(f"{n}={v:.6g}" for n, v in zip(names, p)))
    rep = {
        "fitted_on": "jpsi", "fit_cells": [list(k[1:]) for k in fit],
        "n_truth": n_truth, "tail": {"f": F_TAIL, "k": TAIL_K},
        "shape_bins_z": Z_EDGES.tolist(),
        "params": dict(zip(names, map(float, p))),
        "jpsi_loss": float(best.fun),
        "construction": "expected = f_sig * signal_frac + (1-f_sig) * flat_background_frac; "
                        "raw data fractions, no background subtraction",
        "caveat": "the background is a flat per-bin level from the sideband median; "
                  "the signal normalisation is fixed to 1 - B/N, not profiled",
    }
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


def eval_rochester(n_truth=300_000):
    rep = json.loads(OUT.read_text(encoding="utf-8"))
    p = np.array([rep["params"][k] for k in ("a0", "eta_slope", "b_per_GeV", "sigma_eta", "sigma_phi")])
    out = {"params": rep["params"], "regions": {}}
    for region in ("jpsi", "psi2s", "ups1s"):
        targets = load_targets(region)
        truth = load_truth(region, n_truth)
        cells = rochester_cells(region, *truth, p, seed=23)
        rows = []
        for k, cell in targets.items():
            if k not in cells:
                continue
            sf = sim_fracs(cells[k], cell)
            r = cell_loss(sf, cell)
            if r is None:
                continue
            rows.append({"ieta": k[1], "ipt": k[2], "rms_frac": r[0] ** 0.5,
                         "max_abs_frac": r[1], "n_data": cell["n_data"],
                         "f_sig": cell["f_sig"]})
        out["regions"][region] = {
            "n": len(rows),
            "mean_rms_frac": float(np.mean([x["rms_frac"] for x in rows])) if rows else None,
            "median_rms_frac": float(np.median([x["rms_frac"] for x in rows])) if rows else None,
            "worst_cell": max(rows, key=lambda x: x["rms_frac"]) if rows else None,
            "per_cell": rows,
        }
        print(f"{region:7s} n={len(rows):2d} mean rms frac "
              f"{out['regions'][region]['mean_rms_frac']:.4f} worst "
              f"{out['regions'][region]['worst_cell']}")
    OUT.write_text(json.dumps({**rep, "evaluation": out}, indent=1), encoding="utf-8")
    print(f"updated {OUT}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-rochester", action="store_true")
    ap.add_argument("--eval-rochester", action="store_true")
    ap.add_argument("--n-truth", type=int, default=200_000)
    args = ap.parse_args()
    if args.fit_rochester:
        return fit_rochester(args.n_truth)
    if args.eval_rochester:
        return eval_rochester(args.n_truth)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
