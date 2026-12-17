# -*- coding: utf-8 -*-
"""U6 closure comparison: fit the O chain and the E chain with the U4 model and
report per-cell and merged relative differences, plus a paired event bootstrap.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from otus_fastsim.anchors import cells as cellgrid
from otus_fastsim.anchors.fit import (WINDOWS, fit_poisson_data, fit_upsilon_joint,
                                   fit_weighted_sim, profile_start_upsilon)
from otus_fastsim.closure.chains import mass_from_kin
from otus_fastsim.closure.compare import cell_ids, peak_width

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NBINS = {reg: int(round((hi - lo) / step)) for reg, (lo, hi, step) in WINDOWS.items()
         if reg in ("jpsi", "psi2s", "ups", "z")}
FIT_REGION = {"jpsi": "jpsi", "psi2s": "psi2s", "ups1s": "ups", "z": "z"}


def nbins(region: str) -> int:
    return NBINS[FIT_REGION.get(region, region)]
SEED_BOOT = 20271501
CHAIN_REGION = {"jpsi": "jpsi", "psi2s": "psi2s", "ups1s": "ups", "z": "z"}


def load_chain(path: str, region: str):
    d = np.load(path)
    key = region
    if key + "__global_bin" in d.files:
        pre = key + "__"
    else:  # E-chain files store one region without a prefix
        pre = ""
    gb = d[pre + "global_bin"].astype(np.int64)
    ei = d[pre + "event_index"].astype(np.int64)
    w = d[pre + "weight"].astype(np.float64)
    return {"gb": gb, "ei": ei, "w": w, "sumw2": w * w}


def cells_of(region: str) -> list:
    reg = "z" if region == "z" else "onia"
    return [cellgrid.cell_index(i, j) for (i, j) in cellgrid.cells_for(reg)]


def hist_for(chain, region: str, selector=None, mult=None):
    nb = nbins(region)
    gb = chain["gb"]
    cell = gb // nb
    idx = gb - cell * nb
    w = chain["w"] if mult is None else chain["w"] * mult[chain["ei"]]
    s2 = w * w
    if selector is not None:
        mask = np.isin(cell, selector)
        cell, idx, w, s2 = cell[mask], idx[mask], w[mask], s2[mask]
        keep_cells = selector
    else:
        keep_cells = cells_of(region)
    counts = np.zeros((cellgrid.N_CELLS, nb))
    sumw2 = np.zeros((cellgrid.N_CELLS, nb))
    np.add.at(counts, (cell, idx), w)
    np.add.at(sumw2, (cell, idx), s2)
    return counts, sumw2


# Coarse fixed-sigma grid used only to seed the joint Upsilon fit on closure
# histograms.  The estimator and objective are unchanged; the scan only picks a
# starting point outside the spurious sigma -> 0 basin (see T8a_STATUS.md).
UPSILON_GRID_COMPARE = tuple(round(0.02 * i, 4) for i in range(1, 16))


def fit_one(counts, sumw2, region: str, alpha=None, n=None, seed=None):
    if region == "ups1s":
        y, v = counts.sum(axis=0), sumw2.sum(axis=0)
        if seed is None:
            return profile_start_upsilon(y, alpha=alpha, n=n, sumw2=v, tag="ups",
                                         sigma_grid=UPSILON_GRID_COMPARE, n_refine=2)
        return fit_upsilon_joint(y, alpha=alpha, n=n, sumw2=v, tag="ups",
                                 p0=np.asarray(seed, dtype=float))
    background = "exponential" if region == "z" else "quadratic"
    return fit_weighted_sim(counts.sum(axis=0), sumw2.sum(axis=0), region,
                            alpha=alpha, n=n, background=background)


def rel(a, b):
    if b == 0 or not np.isfinite(b):
        return float("nan")
    return 100.0 * (a - b) / b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True, choices=("cz", "conia"))
    ap.add_argument("--state", default=None, help="resonance for conia (jpsi/psi2s/ups1s)")
    ap.add_argument("--region", default=None, help="fit region key (z, jpsi, psi2s, ups1s)")
    ap.add_argument("--e-npz", required=True)
    ap.add_argument("--o-npz", default=None)
    ap.add_argument("--sigma-source", required=True)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--n", type=float, default=None)
    ap.add_argument("--pseudo", default=None)
    ap.add_argument("--n-boot", type=int, default=100)
    ap.add_argument("--boot-cells", type=int, default=0, help="refit per-cell also inside every bootstrap round")
    ap.add_argument("--n-events", type=int, default=None)
    ap.add_argument("--drop-cells", default="", help="comma-separated anchor-cell ids excluded on both legs")
    ap.add_argument("--tag", default="nominal")
    ap.add_argument("--out", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure.json")
    args = ap.parse_args()

    t0 = time.time()
    region = args.region or ("z" if args.sample == "cz" else args.state)
    creg = CHAIN_REGION.get(region, region)
    o_npz = args.o_npz or os.path.join(PROJECT, "work", "closure",
                                       "chain_o_cz.npz" if args.sample == "cz"
                                       else "chain_o_conia_%s.npz" % args.state)
    o = load_chain(o_npz, creg)
    e = load_chain(os.path.join(PROJECT, args.e_npz), creg)
    n_events = int(args.n_events or (max(o["ei"].max(), e["ei"].max()) + 1))
    drop = {int(x) for x in args.drop_cells.split(",") if x.strip()}
    sel = [c for c in cells_of(creg) if c not in drop]

    out = {"task": "T8a", "step": "U6_closure", "sample": args.sample, "state": args.state,
           "region": region, "tag": args.tag, "n_events": n_events,
           "n_entries_O": int(o["gb"].size), "n_entries_E": int(e["gb"].size),
           "cells": {}, "merged": {}, "drop_cells": sorted(drop),
           "cells_used": list(sel)}

    cell_seed = {}

    def compare(mult=None, cells_in_boot=True, seed=None):
        res = {}
        co, s2o = hist_one(o, creg, sel, mult)
        ce, s2e = hist_one(e, creg, sel, mult)
        fo = fit_one(co, s2o, region, args.alpha, args.n,
                     seed=None if seed is None else seed["O"])
        fe = fit_one(ce, s2e, region, args.alpha, args.n,
                     seed=None if seed is None else seed["E"])
        mu_o, sig_o = peak_width(fo, creg)
        mu_e, sig_e = peak_width(fe, creg)
        res["merged"] = {"mu_O": float(mu_o), "mu_E": float(mu_e), "sigma_O": float(sig_o),
                         "sigma_E": float(sig_e), "rel_mu_pct": rel(mu_e, mu_o),
                         "rel_sigma_pct": rel(sig_e, sig_o),
                         "chi2_ndf_O": fo.chi2_ndf, "chi2_ndf_E": fe.chi2_ndf,
                         "objective_O": float(fo.objective), "objective_E": float(fe.objective),
                         "converged_O": bool(fo.converged), "converged_E": bool(fe.converged),
                         "params_O": [float(x) for x in fo.params],
                         "params_E": [float(x) for x in fe.params]}
        per = {}
        for c in (sel if cells_in_boot else ()):
            cco = np.zeros((cellgrid.N_CELLS, nbins(region))); cco[c] = co[c]
            cce = np.zeros_like(cco); cce[c] = ce[c]
            s2co = np.zeros_like(cco); s2co[c] = s2o[c]
            s2ce = np.zeros_like(cce); s2ce[c] = s2e[c]
            f1 = (fit_one(cco, s2co, region, args.alpha, args.n,
                         seed=cell_seed.get(("O", c)))
                  if cco[c].sum() > 0 else None)
            f2 = (fit_one(cce, s2ce, region, args.alpha, args.n,
                         seed=cell_seed.get(("E", c)))
                  if cce[c].sum() > 0 else None)
            if f1 is None or f2 is None:
                continue
            cell_seed[("O", c)] = f1.params
            cell_seed[("E", c)] = f2.params
            m1, s1 = peak_width(f1, creg)
            m2, s2 = peak_width(f2, creg)
            per[str(c)] = {"mu_O": float(m1), "mu_E": float(m2), "sigma_O": float(s1),
                           "sigma_E": float(s2), "rel_mu_pct": rel(m2, m1),
                           "rel_sigma_pct": rel(s2, s1),
                           "chi2_ndf_O": f1.chi2_ndf, "chi2_ndf_E": f2.chi2_ndf}
        res["cells"] = per
        return res

    nominal = compare()
    out.update(nominal)
    seeds = ({"O": nominal["merged"]["params_O"], "E": nominal["merged"]["params_E"]}
             if region == "ups1s" else None)
    boot_cells = bool(args.boot_cells)
    # paired event bootstrap
    if args.n_boot > 0:
        rng = np.random.default_rng(SEED_BOOT)
        p = np.full(n_events, 1.0 / n_events)
        bm, bs = [], []
        for _ in range(args.n_boot):
            mult = rng.multinomial(n_events, p).astype(np.float64)
            r = compare(mult, cells_in_boot=boot_cells, seed=seeds)["merged"]
            bm.append(r["rel_mu_pct"]); bs.append(r["rel_sigma_pct"])
        bm = np.asarray(bm); bs = np.asarray(bs)
        ok = np.isfinite(bm) & np.isfinite(bs)
        out["bootstrap"] = {"n_boot": args.n_boot, "seed": SEED_BOOT, "n_ok": int(ok.sum()),
                            "rel_mu_pct_mean": float(bm[ok].mean()), "rel_mu_pct_err": float(bm[ok].std(ddof=1)),
                            "rel_sigma_pct_mean": float(bs[ok].mean()), "rel_sigma_pct_err": float(bs[ok].std(ddof=1)),
                            "rel_mu_q16": float(np.quantile(bm[ok], 0.16)), "rel_mu_q84": float(np.quantile(bm[ok], 0.84)),
                            "rel_sigma_q16": float(np.quantile(bs[ok], 0.16)), "rel_sigma_q84": float(np.quantile(bs[ok], 0.84))}
    else:
        out["bootstrap"] = None
    out["flag"] = {"mu_significant": bool(abs(out["merged"]["rel_mu_pct"]) > 0.05),
                   "sigma_significant": bool(abs(out["merged"]["rel_sigma_pct"]) > 1.0)}
    out["wall_s"] = round(time.time() - t0, 1)

    path = os.path.join(PROJECT, args.out)
    prev = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            prev = json.load(fh)
    prev.setdefault("cases", {})["%s_%s_%s" % (args.sample, args.state or "", args.tag)] = out
    prev["model"] = {"z": "voigt fixed gamma=1.2476 + exponential bkg",
                     "onia": "crystal ball alpha,n fixed from fsr_v2 + quadratic bkg" if region != "z" else None}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(prev, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


def hist_one(chain, region, sel, mult):
    """Histogram restricted to the region's anchor cells (off-grid rows are dropped)."""
    nb = nbins(region)
    gb = chain["gb"]
    cell = gb // nb
    idx = gb - cell * nb
    keep = np.isin(cell, np.asarray(sel, dtype=np.int64))
    cell, idx = cell[keep], idx[keep]
    w = chain["w"][keep] if mult is None else chain["w"][keep] * mult[chain["ei"][keep]]
    counts = np.zeros((cellgrid.N_CELLS, nb))
    sumw2 = np.zeros((cellgrid.N_CELLS, nb))
    np.add.at(counts, (cell, idx), w)
    np.add.at(sumw2, (cell, idx), w * w)
    return counts, sumw2


if __name__ == "__main__":
    raise SystemExit(main())
