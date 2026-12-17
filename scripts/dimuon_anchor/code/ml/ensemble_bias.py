"""Calibrate the closure instrument: how much of it is the truth ensemble?

The closure compares

    numerator   sigma of R_model applied to truth ensemble E
    denominator sigma_meas, measured on the DATA, i.e. R_true applied to the
                data's own ensemble E_data

When E = E_data the ratio isolates the response. When E is the generator prior,
which is softer and more forward, the numerator and the denominator are responses
applied to DIFFERENT ensembles, and the ratio inherits that difference.

This script measures that difference directly. A single FIXED response is applied
to both ensembles in the same cells, and the per-cell width ratio

    bias_c = sigma(E_prior, R) / sigma(E_data, R)

is reported. It is the part of the closure signal that has nothing to do with the
model. If it is comparable to the observed closure gap between the two truth
routes, then the closure cannot separate a response error from an ensemble
mismatch, and that is a property of the instrument rather than of any model.

Run:  python code/ml/ensemble_bias.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from measure_anchor import ETA_EDGES, PT_EDGES  # noqa: E402
from ml import prior_fiducial as pf  # noqa: E402
from ml.fastsim import pair_observables  # noqa: E402
from ml.neural_response import soft_core_sigma  # noqa: E402
from ml.rochester_baseline import (  # noqa: E402
    F_TAIL, TAIL_K, TOL, anchor_bins, masses, truth_binned,
)
from otus_core import RESONANCES  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "ensemble_bias.json"
ZP = Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "dimuon_zprior.npz"
DSET = Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1"
M0 = RESONANCES["jpsi"].mass

# the response used for the calibration: the fitted Rochester-type family.
# It is fixed, so any difference between ensembles is not a model difference.
P_FIXED = np.array([0.00913, 0.406, 3.404e-4, 3.252e-4, 1.311e-5])


def _data_pt_sample():
    ptd = []
    for f in sorted(DSET.glob("part-*.npz"))[:6]:
        with np.load(f) as d:
            m = d["m"]
            sel = (m > M0 - 0.15) & (m < M0 + 0.15)
            ptd.append(d["pt"][sel])
        if sum(a.size for a in ptd) > 800_000:
            break
    return np.concatenate(ptd)


def prior_binned(region, n_per_cell=40000, prior_npz=None, prior_fiducial=False,
                 out_of_grid="clamp", rw_grid="legacy", min_cell=300):
    """Prior pairs binned into the same cells, reweighted in pair pT to the data."""
    z = np.load(prior_npz or ZP)
    ptd = _data_pt_sample()
    grid = pf.build_rw_grid(ptd, rw_grid, legacy_max=60.0)
    hd, _ = np.histogram(ptd, bins=grid)
    hp, _ = np.histogram(z[f"{region}__pt"], bins=grid)
    ratio = (hd + 1.0) / (hp + 1.0)

    pt1, eta1, phi1 = z[f"{region}__pt1"], z[f"{region}__eta1"], z[f"{region}__phi1"]
    pt2, eta2, phi2 = z[f"{region}__pt2"], z[f"{region}__eta2"], z[f"{region}__phi2"]
    ptpair = z[f"{region}__pt"]
    if prior_fiducial:
        keep = pf.fiducial_mask(pt1, eta1, pt2, eta2)
        pt1, eta1, phi1, pt2, eta2, phi2, ptpair = (
            a[keep] for a in (pt1, eta1, phi1, pt2, eta2, phi2, ptpair))
    abseta = 0.5 * (np.abs(eta1) + np.abs(eta2))
    apt = 0.5 * (pt1 + pt2)
    ie, ip = pf.cell_index(abseta, apt, out_of_grid)
    w = ratio[np.clip(np.searchsorted(grid, ptpair, side="right") - 1,
                      0, grid.size - 2)]
    if out_of_grid == "drop":
        ok = (ie >= 0) & (ip >= 0)
        pt1, eta1, phi1, pt2, eta2, phi2 = (
            a[ok] for a in (pt1, eta1, phi1, pt2, eta2, phi2))
        w = w[ok]; ie = ie[ok]; ip = ip[ok]
    out = {}
    rng = np.random.default_rng(3)
    for cell in set(zip(ie.tolist(), ip.tolist())):
        sel = np.where((ie == cell[0]) & (ip == cell[1]))[0]
        if sel.size < min_cell:
            continue
        p = w[sel] / w[sel].sum()
        take = rng.choice(sel, size=min(n_per_cell, sel.size * 4), replace=True, p=p)
        out[cell] = (pt1[take], eta1[take], phi1[take],
                     pt2[take], eta2[take], phi2[take])
    return out


def width_of(truth, p, seed=11):
    """Apply the fixed response to a truth tuple and return the core width."""
    pt1, eta1, phi1, pt2, eta2, phi2 = truth
    rng = np.random.default_rng(seed)
    m = masses(pt1, eta1, phi1, pt2, eta2, phi2, p, rng)
    s, _ = soft_core_sigma(torch.as_tensor(m, dtype=torch.float32), M0)
    return float(s)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT),
                    help="output JSON (default: results/ml/ensemble_bias.json)")
    ap.add_argument("--prior-npz", default=None,
                    help="prior npz; default work/zpriors/dimuon_zprior.npz")
    ap.add_argument("--prior-fiducial", action="store_true",
                    help="apply the single-muon acceptance to the prior sample")
    ap.add_argument("--prior-out-of-grid", choices=("clamp", "drop"), default="clamp")
    ap.add_argument("--rw-grid", choices=("legacy", "wide"), default="legacy")
    ap.add_argument("--n-bootstrap", type=int, default=0,
                    help="resample the selected prior events per cell and add a "
                         "statistical error on each width ratio")
    ap.add_argument("--min-prior-events", type=int, default=300,
                    help="skip prior cells with fewer selected events (default 300)")
    args = ap.parse_args()
    out = Path(args.out)
    numeric = (args.prior_fiducial or args.prior_out_of_grid != "clamp"
               or args.rw_grid != "legacy" or args.prior_npz is not None
               or args.n_bootstrap > 0)
    bins = anchor_bins("jpsi")
    data_t = truth_binned("jpsi")
    prior_t = prior_binned("jpsi", prior_npz=args.prior_npz,
                           prior_fiducial=args.prior_fiducial,
                           out_of_grid=args.prior_out_of_grid,
                           rw_grid=args.rw_grid,
                           min_cell=args.min_prior_events)
    print(f"data cells: {len(data_t)}   prior cells: {len(prior_t)}")

    rows = []
    for k in sorted(set(data_t) & set(prior_t)):
        sd = width_of(data_t[k], P_FIXED)
        sp = width_of(prior_t[k], P_FIXED)
        if sd <= 0:
            continue
        rows.append({"ieta": int(k[0]), "ipt": int(k[1]),
                     "sigma_data_ens": sd, "sigma_prior_ens": sp, "ratio": sp / sd})
    if args.n_bootstrap > 0:
        rng = np.random.default_rng(20261108)
        for row, k in zip(rows, sorted(set(data_t) & set(prior_t))):
            truth = prior_t[k]
            n = truth[0].size
            sd = row["sigma_data_ens"]
            vals = []
            for _ in range(args.n_bootstrap):
                idx = rng.integers(0, n, n)
                vals.append(width_of(tuple(a[idx] for a in truth), P_FIXED) / sd)
            row["ratio_err"] = float(np.std(vals, ddof=1))
            row["abs_dev_over_err"] = float(abs(row["ratio"] - 1.0) / max(row["ratio_err"], 1e-12))
    r = np.array([x["ratio"] for x in rows])
    print(f"\n  the SAME fixed response on both ensembles, {len(rows)} cells:")
    print(f"    sigma(prior ensemble) / sigma(data ensemble): "
          f"median {np.median(r):.4f}   range {r.min():.3f}-{r.max():.3f}")
    print(f"    |log ratio| > 10%: {int(np.sum(np.abs(np.log(r)) > TOL))}/{len(rows)} cells")

    # how big is this compared with the observed gap between the two truth routes?
    a = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "v10_fixedboost" / "hist_validation.json")
                   .read_text(encoding="utf-8"))
    b = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "v12_prior_rw" / "hist_validation.json")
                   .read_text(encoding="utf-8"))
    gap = []
    for x in a["regions"]["jpsi"]["rows"]:
        for y in b["regions"]["jpsi"]["rows"]:
            if (x["ieta"], x["ipt"]) == (y["ieta"], y["ipt"]):
                gap.append(abs(np.log(y["ratio"] / x["ratio"])))
    gap = np.array(gap)
    print(f"\n  observed closure gap between the two routes: median "
          f"{np.median(gap):.4f}, max {gap.max():.4f}")
    print(f"  ensemble-only bias: median {np.median(np.abs(np.log(r))):.4f}, "
          f"max {np.max(np.abs(np.log(r))):.4f}")

    frac = float(np.median(np.abs(np.log(r))) / max(np.median(gap), 1e-9))
    rep = {"cells": len(rows), "response": P_FIXED.tolist(),
           "ratio_prior_over_data": {"median": float(np.median(r)),
                                     "min": float(r.min()), "max": float(r.max())},
           "median_abs_log_bias": float(np.median(np.abs(np.log(r)))),
           "max_abs_log_bias": float(np.max(np.abs(np.log(r)))),
           "observed_route_gap_median": float(np.median(gap)),
           "bias_over_gap": frac,
           "rows": rows,
           "reading": ("a non-zero ensemble bias means the closure ratio is not a "
                       "response measurement alone. The ratio 'bias / observed gap' "
                       "says what fraction of the difference between the two truth "
                       "routes is explained by the ensembles, with the model held fixed.")}
    if numeric:
        rep["numerics"] = {
            "prior_npz": str(args.prior_npz or ZP),
            "prior_fiducial": bool(args.prior_fiducial),
            "prior_out_of_grid": args.prior_out_of_grid,
            "rw_grid": args.rw_grid,
            "min_prior_events": int(args.min_prior_events),
            "n_bootstrap": int(args.n_bootstrap),
        }
        if args.n_bootstrap > 0:
            errs = np.array([row.get("ratio_err", np.nan) for row in rows], dtype=float)
            devs = np.array([row.get("abs_dev_over_err", np.nan) for row in rows], dtype=float)
            rep["bootstrap"] = {
                "median_ratio_err": float(np.nanmedian(errs)),
                "max_abs_dev_over_err": float(np.nanmax(devs)),
                "median_abs_dev_over_err": float(np.nanmedian(devs)),
            }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\n  ensemble bias explains {frac*100:.0f}% of the observed route-to-route gap")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
