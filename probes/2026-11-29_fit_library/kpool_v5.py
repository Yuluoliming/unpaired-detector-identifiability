# -*- coding: utf-8 -*-
"""Sandbox probe: with the fifth-version weights on, does the JPG2 gun pool give the cached pool's window moments?

kpool_compare.py compared the two pools with unit weights: the means agree within 0.271 MeV and the variances
within 1.00 percent, so the cached rows are generator-level and the kernel has been the only smearing.  That probe
says nothing about the weights, and the fit's model side carries the weights.  The fit's nominal J/psi pool is
still the cached model_hi_000_100 npz weighted with the OLD step4 recipe; the data stage's nominal weight is the
fifth version (jpsi_weight_recipe_v5.npz).  kv5theta.py already rebuilt the cached pool with the fifth version and
gave the fit's theta = 0 moments (ktheta_v5_J.json, stride 1).  This script does the same to the JPG2 pool, which is
the sample the data stage will actually use, and compares the two weighted moment sets cell by cell.

Two corrections were made after the first runs, and both matter for the record:

  (1) the mass cut.  The first version selected the pool at the window, m in [2.95, 3.25), on the GENERATOR-LEVEL
      mass of the row.  The cached pool is cut at 2.60-3.55 and the kernel applies the window to the SMEARED mass,
      so rows just outside the window can fluctuate in and rows just inside can fluctuate out.  Cutting at the
      generator-level window removes those entries and shifts the window mean by +0.16 to +0.35 MeV and the
      variance by -1 to -2 percent, which is exactly what the first runs showed.  This version cuts at 2.60-3.55,
      the same range the cached npz uses, and lets the kernel decide the window.
  (2) absy_pre.  The first version passed the signed y_onium where the spectrum is interpolated in |y|; the cache
      stores np.abs(y_onium).  Both are abs here.  (This one made no measurable difference: the first and second
      runs agree to 0.001 MeV.)

Predictions, written before the corrected runs (2026-11-29, sandbox seeds; numbers not to be quoted):
  P1  with the wide mass cut, the first hundred hi files give the cached pool's weighted window mean within
      0.15 MeV in every cell (the remaining difference is the old-recipe mask and the 10M truncation of the
      reference, measured on the npz itself at 0.11 MeV or less);
  P2  the same subset gives the weighted window variance within 1 percent;
  P3  the whole JPG2 sample (200 hi files and the 50 lo files) gives the mean within 0.15 MeV and the variance
      within 1 percent, so adding the lo files changes nothing material;
  P4  every cell's weighted window count is within a factor two of the data's pairs there (the rake normalises the
      tables to the data, so this is a consistency check, not a size check);
  P5  the two halves of the JPG2 file list differ by at most 0.2 MeV and 0.5 percent, i.e. the noise floor is
      below the P1/P2 lines.
If P1 to P3 hold, swapping in the JPG2 pool is bookkeeping and the fit needs no rerun for it; if they fail in a
way that matters to the fit, the twelve parameters have to be refitted on the JPG2 pool.

usage: python -B kpool_v5.py [n_hi] [n_lo]   (GPU).  Writes kpool_v5.json.
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights"),
           os.path.join(ROOT, "probes", "2026-11-27_jpsi_weighting"),
           os.path.join(ROOT, "probes", "2026-11-27_jpsi_spectrum_from_data"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

import kbackend as KB  # noqa: E402
import kfit as KF  # noqa: E402
import kpool_compare as KC  # noqa: E402
import kv5 as KV  # noqa: E402

REC5 = os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights", "jpsi_weight_recipe_v5.npz")
SUMS = ("n_tot", "n_win", "sum_m", "sum_m2", "sum_q", "sum_q2")
MWIN = (2.60, 3.55)          # the cached npz's mass range; the kernel applies the window to the smeared mass
LO_CUT = (7.5, 12.5)         # the cached npz's muon pT range; the weights then zero everything below the steps


def weight_inputs(M):
    """The dict kv5.weights_v5 wants: generator-level pT and |y|, the two muon pT, |y|, dphi, |eta|_hi."""
    return {"mass": M["mass"], "pt_pre": M["pt_onium"], "absy_pre": np.abs(M["y_onium"]),
            "mu_lo": M["mu_lo"], "mu_hi": M["mu_hi"], "absy": M["absy"],
            "dphi": M["dphi"], "abs_eta_hi": M["abs_eta_hi"]}


def one_file(path, rec5):
    """Rows of one JPG2 file that the pool keeps, with the fifth-version weights on them."""
    a = np.fromfile(path, dtype=np.float32).reshape(-1, len(KC.COLS)).astype(np.float64)
    v = {k: a[:, i] for i, k in enumerate(KC.COLS)}
    v["q1"], v["q2"] = -v["q1"], -v["q2"]
    lo = np.minimum(v["pt1"], v["pt2"])
    hi = np.maximum(v["pt1"], v["pt2"])
    pre = (v["m"] >= MWIN[0]) & (v["m"] < MWIN[1]) & (lo >= LO_CUT[0]) & (hi >= LO_CUT[1])
    v = {k: x[pre] for k, x in v.items()}
    d = KC.P1.derived(v)
    ok = np.isin(d["cell"], KC.P1.ONIA)
    if int(ok.sum()) == 0:
        return None, 0
    M = {k: x[ok] for k, x in v.items()}
    for k, x in d.items():
        M[k] = x[ok]
    M["mass"] = M["m"]
    w = KV.weights_v5(weight_inputs(M), rec5).astype(np.float64)
    keep = np.flatnonzero(w > 0)
    if keep.size == 0:
        return None, M["mass"].size
    return KC.pool_of(M, keep), int(M["mass"].size), w[keep]


def accumulate(acc, sums):
    for c, d in sums.items():
        t = acc.setdefault(int(c), {k: 0.0 for k in SUMS})
        for k in SUMS:
            t[k] += float(d[k])


def moments_from(acc, cells):
    out = {}
    for c in cells:
        d = acc.get(int(c))
        if d is None or d["n_win"] <= 0:
            out[int(c)] = {"fw": 0.0, "n": 0.0, "mean": np.nan, "var": np.nan, "charge": np.nan}
            continue
        n = d["n_win"]
        mean = d["sum_m"] / n
        out[int(c)] = {"fw": n / d["n_tot"], "n": n, "mean": mean, "var": d["sum_m2"] / n - mean * mean,
                       "charge": d["sum_q"] / n}
    return out


def data_numbers():
    """Per cell: the data's pairs in the window, and the error of the mean and of the variance from them."""
    d = KF.data_four("J")
    out = {}
    for c in KF.CELLS["J"]:
        r = d.get(c)
        if r is None:
            continue
        n = float(r["n_tot"])
        var = float(r["mom"][1])
        out[int(c)] = {"n_data": n, "sd_mean": float(np.sqrt(max(var, 0.0) / max(n - 1.0, 1.0))),
                       "sd_var": float(var * np.sqrt(2.0 / max(n - 1.0, 1.0)))}
    return out


def main():
    t0 = time.time()
    n_hi = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    n_lo = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    rec5 = np.load(REC5)
    hi = sorted(glob.glob(os.path.join(KC.JPG2, "hi_*.bin")))[:n_hi]
    lo = sorted(glob.glob(os.path.join(KC.JPG2, "lo_*.bin")))[:n_lo]
    files = hi + lo
    n_first = min(100, len(hi))
    acc, accA, accB, acc100 = {}, {}, {}, {}
    rows, kept, wsum = 0, 0, 0.0
    for i, p in enumerate(files):
        pool, nrow, w = one_file(p, rec5)
        rows += nrow
        if pool is None:
            continue
        kept += pool["n"]
        wsum += float(w.sum())
        sums, _ = KB.model_cell_sums("J", None, pool, w)
        accumulate(acc, sums)
        accumulate(accA if i % 2 == 0 else accB, sums)
        if i < n_first:
            accumulate(acc100, sums)
        print("file %3d/%d: %d kept, %d rows so far" % (i + 1, len(files), pool["n"], kept), flush=True)
    print("rows %d, kept %d, sum of weights %.1f" % (rows, kept, wsum), flush=True)

    mo = moments_from(acc, KF.CELLS["J"])
    m100 = moments_from(acc100, KF.CELLS["J"])
    mA = moments_from(accA, KF.CELLS["J"])
    mB = moments_from(accB, KF.CELLS["J"])
    ref = json.load(open(os.path.join(HERE, "ktheta_v5_J.json"), encoding="utf-8"))["theta0"]
    dn = data_numbers()
    res = {"n_hi_files": len(hi), "n_lo_files": len(lo), "n_first100": n_first,
           "rows": rows, "kept": kept, "sum_weights": wsum, "mass_cut": list(MWIN),
           "cells": {}}
    worst = {"p1": 0.0, "p2": 0.0, "p3_mean": 0.0, "p3_var": 0.0, "p4": 1e9, "p5_mean": 0.0, "p5_var": 0.0,
             "in_data_error": 0.0}
    print("\ncell | cached-v5 | JPG2-100 dmean dvar | JPG2-all dmean dvar | halves dmean dvar | cnt/data | dmean/data-err")
    for c in KF.CELLS["J"]:
        a, b, c100 = ref.get(str(c)), mo.get(int(c)), m100.get(int(c))
        A, B = mA.get(int(c)), mB.get(int(c))
        if a is None or b is None or b["n"] <= 0:
            continue
        d100 = 1000.0 * (c100["mean"] - a["mean"])
        dv100 = 100.0 * (c100["var"] / a["var"] - 1.0)
        halves = float(1000.0 * (A["mean"] - B["mean"])) if (A["n"] > 0 and B["n"] > 0) else float("nan")
        halves_var = float(100.0 * (A["var"] / B["var"] - 1.0)) if (A["n"] > 0 and B["n"] > 0) else float("nan")
        row = {"cached": {k: float(a[k]) for k in ("fw", "n", "mean", "var", "charge")},
               "jpg2_first100": {k: float(c100[k]) for k in ("fw", "n", "mean", "var", "charge")},
               "jpg2_all": {k: float(b[k]) for k in ("fw", "n", "mean", "var", "charge")},
               "dmean_first100_MeV": d100, "dvar_first100_percent": dv100,
               "dmean_all_MeV": 1000.0 * (b["mean"] - a["mean"]),
               "dvar_all_percent": 100.0 * (b["var"] / a["var"] - 1.0),
               "halves_dmean_MeV": halves, "halves_dvar_percent": halves_var}
        if int(c) in dn:
            row["count_over_data"] = b["n"] / dn[int(c)]["n_data"]
            row["data_error_of_mean_MeV"] = 1000.0 * dn[int(c)]["sd_mean"]
            row["dmean_over_data_error"] = row["dmean_all_MeV"] / row["data_error_of_mean_MeV"]
            worst["p4"] = min(worst["p4"], row["count_over_data"])
            worst["in_data_error"] = max(worst["in_data_error"], abs(row["dmean_over_data_error"]))
        if np.isfinite(halves):
            worst["p5_mean"] = max(worst["p5_mean"], abs(halves))
        if np.isfinite(halves_var):
            worst["p5_var"] = max(worst["p5_var"], abs(halves_var))
        worst["p1"] = max(worst["p1"], abs(d100))
        worst["p2"] = max(worst["p2"], abs(dv100))
        worst["p3_mean"] = max(worst["p3_mean"], abs(row["dmean_all_MeV"]))
        worst["p3_var"] = max(worst["p3_var"], abs(row["dvar_all_percent"]))
        res["cells"][str(c)] = row
        print(" %3d | %.4f %.3e | %+.3f %+.2f | %+.3f %+.2f | %+.3f %+.2f | %.2f | %+.3f"
              % (c, a["mean"], a["var"], d100, dv100, row["dmean_all_MeV"], row["dvar_all_percent"],
                 halves, halves_var, row.get("count_over_data", float("nan")),
                 row.get("dmean_over_data_error", float("nan"))), flush=True)

    chi2_move = 0.0
    for c, row in res["cells"].items():
        if "data_error_of_mean_MeV" not in row:
            continue
        chi2_move += row["dmean_over_data_error"] ** 2
        if int(c) in dn:
            dv = row["jpg2_all"]["var"] - row["cached"]["var"]
            chi2_move += (dv / dn[int(c)]["sd_var"]) ** 2
    res["predictions"] = {
        "P1_max_abs_dmean_first100_MeV": float(worst["p1"]), "P1_passed": bool(worst["p1"] <= 0.15),
        "P2_max_abs_dvar_first100_percent": float(worst["p2"]), "P2_passed": bool(worst["p2"] <= 1.0),
        "P3_max_abs_dmean_all_MeV": float(worst["p3_mean"]),
        "P3_max_abs_dvar_all_percent": float(worst["p3_var"]),
        "P3_passed": bool(worst["p3_mean"] <= 0.15 and worst["p3_var"] <= 1.0),
        "P4_min_count_over_data": float(worst["p4"]), "P4_passed": bool(0.5 <= worst["p4"] <= 2.0),
        "P5_max_abs_halves_dmean_MeV": float(worst["p5_mean"]),
        "P5_max_abs_halves_dvar_percent": float(worst["p5_var"]),
        "P5_passed": bool(worst["p5_mean"] <= 0.2 and worst["p5_var"] <= 0.5),
        "max_abs_dmean_over_data_error": float(worst["in_data_error"])}
    res["chi2_move_diagonal"] = float(chi2_move)
    res["wall_seconds"] = time.time() - t0
    print("\npredictions: %s" % json.dumps(res["predictions"]))
    json.dump(res, open(os.path.join(HERE, "kpool_v5.json"), "w", encoding="utf-8"), indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("wrote kpool_v5.json, %.0f s" % res["wall_seconds"])


if __name__ == "__main__":
    main()
