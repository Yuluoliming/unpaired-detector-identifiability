# -*- coding: utf-8 -*-
"""U6 C-onia Upsilon(1S): per-cell closure values, analytic errors, and a paired
event bootstrap over the per-cell relative differences, plus an inverse-variance
weighted aggregation across the 12 anchor cells.

Why this exists: the pre-registered "merge the 12 histograms and fit the joint
1S+2S+3S model" quantity is not identifiable on a pure-Upsilon(1S) pseudo data
sample (the joint fit can place the single peak in any of the three components;
see docs/T8a_STATUS.md, blocker record 4). The per-cell fits are well behaved, so
the merged number reported here is a report-level aggregation of the per-cell
relative differences, with the aggregation rule declared in the report. Nothing
in the estimator, the binning, the window or the line shape is changed.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from otus_fastsim.anchors import cells as cellgrid
from otus_fastsim.anchors.fit import fit_upsilon_joint, profile_start_upsilon
from otus_fastsim.closure.compare import cell_ids, peak_width

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NBINS = 2500
SEED_BOOT = 20271501
UPSILON_GRID = tuple(round(0.02 * i, 4) for i in range(1, 16))


def load_chain(path: str):
    d = np.load(path)
    pre = "ups__" if "ups__global_bin" in d.files else ""
    return {"gb": d[pre + "global_bin"].astype(np.int64),
            "ei": d[pre + "event_index"].astype(np.int64),
            "w": d[pre + "weight"].astype(np.float64)}


def hist_cell(chain, sel, c, mult=None):
    gb = chain["gb"]
    cell = gb // NBINS
    idx = gb - cell * NBINS
    keep = cell == c
    idx = idx[keep]
    w = chain["w"][keep] if mult is None else chain["w"][keep] * mult[chain["ei"][keep]]
    counts = np.zeros(NBINS)
    sumw2 = np.zeros(NBINS)
    np.add.at(counts, idx, w)
    np.add.at(sumw2, idx, w * w)
    return counts, sumw2


def fit_cell(counts, sumw2, alpha, n, seed=None):
    y, v = counts, sumw2
    if seed is None:
        return profile_start_upsilon(y, alpha=alpha, n=n, sumw2=v, tag="ups",
                                     sigma_grid=UPSILON_GRID, n_refine=2)
    return fit_upsilon_joint(y, alpha=alpha, n=n, sumw2=v, tag="ups",
                             p0=np.asarray(seed, dtype=float))


def rel(a, b):
    if not np.isfinite(b) or b == 0:
        return float("nan")
    return 100.0 * (a - b) / b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--o-npz", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_o_conia_ups1s.npz")
    ap.add_argument("--e-npz", required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--n", type=float, required=True)
    ap.add_argument("--n-boot", type=int, default=100)
    ap.add_argument("--n-events", type=int, default=None)
    ap.add_argument("--tag", default="nominal")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()

    o = load_chain(os.path.join(PROJECT, args.o_npz))
    e = load_chain(os.path.join(PROJECT, args.e_npz))
    sel = [cellgrid.cell_index(i, j) for (i, j) in cellgrid.cells_for("onia")]
    n_events = int(args.n_events or (max(o["ei"].max(), e["ei"].max()) + 1))

    out = {"task": "T8a", "step": "U6_ups_aggregate", "tag": args.tag,
           "region": "ups1s", "alpha": args.alpha, "n": args.n,
           "n_events": n_events, "n_boot": args.n_boot, "seed": SEED_BOOT,
           "aggregation": "inverse-variance weighted mean over the 12 onia anchor cells "
                          "of the per-cell (E-O)/O values, weights from the nominal "
                          "per-cell fit errors; bootstrap keeps the weights fixed",
           "cells": {}}

    nominal = {}
    for c in sel:
        co, s2o = hist_cell(o, sel, c)
        ce, s2e = hist_cell(e, sel, c)
        fo = fit_cell(co, s2o, args.alpha, args.n)
        fe = fit_cell(ce, s2e, args.alpha, args.n)
        mo, so = peak_width(fo, "ups")
        me, se = peak_width(fe, "ups")
        rmu, rsg = rel(me, mo), rel(se, so)
        ermu = 100.0 * float(np.hypot(fo.errors[3] / mo, fe.errors[3] / me)) if np.all(np.isfinite(fo.errors[3:5])) and np.all(np.isfinite(fe.errors[3:5])) else float("nan")
        ersg = 100.0 * float(np.hypot(fo.errors[4] / so, fe.errors[4] / se)) if np.all(np.isfinite(fo.errors[3:5])) and np.all(np.isfinite(fe.errors[3:5])) else float("nan")
        nominal[c] = {"mu_O": float(mo), "mu_E": float(me), "sigma_O": float(so), "sigma_E": float(se),
                      "rel_mu_pct": rmu, "rel_sigma_pct": rsg,
                      "err_mu_pct": ermu, "err_sigma_pct": ersg,
                      "params_O": [float(x) for x in fo.params], "params_E": [float(x) for x in fe.params],
                      "chi2_ndf_O": fo.chi2_ndf, "chi2_ndf_E": fe.chi2_ndf,
                      "objective_O": float(fo.objective), "objective_E": float(fe.objective)}
        out["cells"][str(c)] = dict(nominal[c])

    def aggregate(values, errs):
        vals = np.asarray(values, dtype=float)
        errs = np.asarray(errs, dtype=float)
        ok = np.isfinite(vals) & np.isfinite(errs) & (errs > 0)
        w = 1.0 / errs[ok] ** 2
        return float(np.sum(w * vals[ok]) / np.sum(w)), int(ok.sum()), w

    cells_list = [c for c in sel if str(c) in out["cells"]]
    mu_vals = [out["cells"][str(c)]["rel_mu_pct"] for c in cells_list]
    sg_vals = [out["cells"][str(c)]["rel_sigma_pct"] for c in cells_list]
    mu_err = [out["cells"][str(c)]["err_mu_pct"] for c in cells_list]
    sg_err = [out["cells"][str(c)]["err_sigma_pct"] for c in cells_list]
    mu_agg, n_mu, w_mu = aggregate(mu_vals, mu_err)
    sg_agg, n_sg, w_sg = aggregate(sg_vals, sg_err)

    boot_mu, boot_sg, boot_cells = [], [], {str(c): [] for c in cells_list}
    if args.n_boot > 0:
        rng = np.random.default_rng(SEED_BOOT)
        p = np.full(n_events, 1.0 / n_events)
        for ib in range(args.n_boot):
            mult = rng.multinomial(n_events, p).astype(np.float64)
            vals_mu, vals_sg, errs_mu, errs_sg = [], [], [], []
            for c in cells_list:
                co, s2o = hist_cell(o, sel, c, mult)
                ce, s2e = hist_cell(e, sel, c, mult)
                try:
                    fo = fit_cell(co, s2o, args.alpha, args.n,
                                  seed=out["cells"][str(c)]["params_O"])
                    fe = fit_cell(ce, s2e, args.alpha, args.n,
                                  seed=out["cells"][str(c)]["params_E"])
                    mo, so = peak_width(fo, "ups")
                    me, se = peak_width(fe, "ups")
                    rm, rs = rel(me, mo), rel(se, so)
                except Exception:
                    rm, rs = float("nan"), float("nan")
                boot_cells[str(c)].append([rm, rs])
                vals_mu.append(rm); vals_sg.append(rs)
                errs_mu.append(out["cells"][str(c)]["err_mu_pct"])
                errs_sg.append(out["cells"][str(c)]["err_sigma_pct"])
            if ib % 10 == 0:
                print("boot", ib, flush=True)
            bm, _, _ = aggregate(vals_mu, errs_mu)
            bs, _, _ = aggregate(vals_sg, errs_sg)
            boot_mu.append(bm); boot_sg.append(bs)

    def summarise(boot, central):
        arr = np.asarray(boot, dtype=float)
        ok = np.isfinite(arr)
        return {"central_pct": central, "n_ok": int(ok.sum()),
                "boot_mean_pct": float(arr[ok].mean()) if ok.any() else float("nan"),
                "boot_err_pct": float(arr[ok].std(ddof=1)) if ok.sum() > 1 else float("nan"),
                "q16": float(np.quantile(arr[ok], 0.16)) if ok.any() else float("nan"),
                "q84": float(np.quantile(arr[ok], 0.84)) if ok.any() else float("nan")}

    out["merged_aggregate"] = {
        "mu": summarise(boot_mu, mu_agg),
        "sigma": summarise(boot_sg, sg_agg),
        "n_cells_used_mu": n_mu, "n_cells_used_sigma": n_sg,
    }
    out["bootstrap_cells"] = {k: v for k, v in boot_cells.items()}
    out["wall_s"] = round(time.time() - t0, 1)
    path = os.path.join(PROJECT, args.out)
    prev = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            prev = json.load(fh)
    prev.setdefault("cases", {})["conia_ups1s_%s" % args.tag] = out
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(prev, fh, indent=2)
    print(json.dumps(out["merged_aggregate"], indent=2))
    print("wall_s", out["wall_s"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())