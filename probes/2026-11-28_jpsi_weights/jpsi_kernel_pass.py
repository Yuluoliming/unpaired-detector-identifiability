# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): the weighted J/psi sample JPG2 through the frozen kernel, in
the statistics of the fit, beside the old J/psi model sample (19,914 pairs, 300 draws each).

Both go through g3fit3_gpu.make_model at theta = 0.  Per cell (the twelve phi bins added up): the mean mass, the
standard deviation, the number of entries.  The new sample carries the weights of jpsi_weights.py (zero for a
softer muon below 8 or a harder muon below 13 GeV AT GENERATOR LEVEL; the fit will have to cut after the kernel,
which the library does not do yet).  The old sample has no such cut and another kinematic distribution, so
old against new in the cells they share is a size, not a test.

Also: the recipe (jpsi_weight.py) must give back the weights of jpsi_weights.py (stored for the first rows).

Written before looking (2026-11-28, 04:45):
 P1  the recipe reproduces the stored weights to a relative 1e-9.
 P2  the cells 1, 6, 11, 16 have less than 2% of the new sample's weight after the kernel; the eight cells
     2, 3, 7, 8, 12, 13, 17, 18 each have more than 2%.  Probability 0.7.
 P3  in the cells 2, 7, 12, 17 the mean mass of the new sample is within 3 MeV of the old sample's, and the
     standard deviation within 10%.  Probability 0.6.
 P4  the model's error on the mean mass of a cell (from the effective number of pairs used here) is below a
     third of the data's statistical error in each of the eight cells.  Probability 0.7.

Added after the weights were made (04:45), before this script was run:
 P5  with one more factor in (opening angle in phi, |eta| of the harder muon), same kernel draws: the mean mass
     of each of the eight cells moves by less than 0.02 MeV and the standard deviation by less than 0.5%.
     Probability 0.6.

usage: python -B jpsi_kernel_pass.py      (GPU)
"""
import json
import os
import sys
import time

import numpy as np

os.environ.setdefault("G3FIT3_GPU_RNG", "torch")
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "task_book", "G3_payload"))
sys.path.insert(0, HERE)
import g3fit3 as G3  # noqa: E402
import g3fit3_gpu as GG  # noqa: E402
import jpsi_weight as JW  # noqa: E402

CACHE = "D:/otus_program_data/probe_cache/jpsi_weights_2026-11-28/model_hi_000_100.npz"
CELLS = (1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18)
N_USE = 8000000
M_NOM = 3.0969


def to_np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def per_cell(sm):
    s = sm.reshape(len(CELLS), -1, sm.shape[-1]).sum(axis=1)       # (cells, 10)
    mu = s[:, 1] / s[:, 0]
    var = s[:, 2] / s[:, 0] - mu * mu
    return {"weight": s[:, 0], "entries": s[:, 9], "mean": M_NOM + mu, "sd": np.sqrt(var)}


def main():
    t0 = time.time()
    GG.setup()
    rec = JW.load_recipe(os.path.join(HERE, "jpsi_weight_recipe.npz"))
    with np.load(CACHE) as z:
        M = {k: z[k] for k in z.files}
    f64 = lambda k: M[k].astype(np.float64)
    w = JW.weight(rec, f64("pt_pre"), f64("absy_pre"), f64("mu_lo"), f64("mu_hi"), f64("absy"))
    ref = rec["check_weights_first_rows"]
    p1 = float(np.max(np.abs(w[:ref.size] - ref) / np.maximum(ref, 1e-300)[...] * (ref > 0)))
    print("recipe against the stored weights of the first %d rows: largest relative difference %.1e ; zero where zero: %s" % (
        ref.size, p1, bool(np.all((w[:ref.size] == 0) == (ref == 0)))))
    keep = np.flatnonzero(w > 0)[:N_USE]
    n = keep.size
    cat = lambda a, b: np.concatenate([M[a][keep], M[b][keep]])
    pool = {"n": int(n), "q": cat("q1", "q2").astype(np.int8), "pt": cat("pt1", "pt2").astype(np.float32), "gpt": cat("pt1", "pt2").astype(np.float64),
            "eta": cat("eta1", "eta2").astype(np.float32), "phi": cat("phi1", "phi2").astype(np.float32)}
    wk = w[keep]
    cell_gen = M["cell"][keep]
    win_gen = (M["mass"][keep] >= 2.95) & (M["mass"][keep] < 3.25)
    t1 = time.time()
    P = GG.pool_to_device(pool)
    m = GG.make_model("J", P, np.arange(n), [74150001], n_rep=1, weights=wk)
    new = per_cell(to_np(GG.model_sums(m, None)))
    GG.free(m)
    t_new = time.time() - t1
    m = GG.make_model("J", P, np.arange(n), [74150001], n_rep=1, weights=wk * JW.variant_factor(rec, f64("dphi")[keep], f64("abs_eta_hi")[keep]))
    var = per_cell(to_np(GG.model_sums(m, None)))
    GG.free(m)
    old_pool = G3.pool_j()
    P = GG.pool_to_device(old_pool)
    m = GG.make_model("J", P, np.arange(old_pool["n"]), [74150002], n_rep=300, weights=old_pool["w"])
    old = per_cell(to_np(GG.model_sums(m, None)))
    GG.free(m)
    with open(os.path.join(HERE, "jpsi_weights.json"), encoding="utf-8") as f:
        data_cells = json.load(f)["check_1"]["cells"]
    res = {"pairs_used": int(n), "seconds_new_sample_one_pass": round(t_new, 1), "recipe_largest_relative_difference": p1, "cells": {}}
    print("new sample: %d pairs, one pass through the kernel and the sums in %.1f s" % (n, t_new))
    print("%4s | %9s %9s %8s | %9s %9s %8s | %8s %8s | %10s %9s %9s %7s" % (
        "cell", "old mean", "old sd", "old shr", "new mean", "new sd", "new shr", "d mean", "sd ratio", "data sig", "err data", "err model", "ratio"))
    for i, c in enumerate(CELLS):
        k = win_gen & (cell_gen == c)
        neff = float(wk[k].sum() ** 2 / (wk[k] ** 2).sum()) if k.any() else 0.0
        sig = float(data_cells[str(c)]["data_signal"])
        e_data = 1000 * new["sd"][i] / np.sqrt(sig) if sig > 100 else float("nan")
        e_model = 1000 * new["sd"][i] / np.sqrt(neff) if neff > 100 else float("nan")
        row = {"old_mean_GeV": float(old["mean"][i]), "old_sd_MeV": 1000 * float(old["sd"][i]), "old_share": float(old["weight"][i] / old["weight"].sum()),
               "new_mean_GeV": float(new["mean"][i]), "new_sd_MeV": 1000 * float(new["sd"][i]), "new_share": float(new["weight"][i] / new["weight"].sum()),
               "new_minus_old_MeV": 1000 * float(new["mean"][i] - old["mean"][i]), "sd_ratio": float(new["sd"][i] / old["sd"][i]),
               "variant_minus_main_mean_MeV": 1000 * float(var["mean"][i] - new["mean"][i]), "variant_over_main_sd": float(var["sd"][i] / new["sd"][i]),
               "data_signal_above_the_steps": sig, "effective_pairs_used_here": neff, "data_error_MeV": float(e_data), "model_error_MeV": float(e_model)}
        res["cells"][str(c)] = row
        print("%4d | %9.5f %9.2f %8.4f | %9.5f %9.2f %8.4f | %+8.2f %8.3f | %10.0f %9.3f %9.3f %7.2f" % (
            c, row["old_mean_GeV"], row["old_sd_MeV"], row["old_share"], row["new_mean_GeV"], row["new_sd_MeV"], row["new_share"], row["new_minus_old_MeV"],
            row["sd_ratio"], sig, e_data, e_model, e_model / e_data if e_data == e_data else float("nan")))
    print("variant minus main (same draws): mean in MeV, sd ratio: " + "  ".join("%s: %+.4f, %.4f" % (c, r["variant_minus_main_mean_MeV"], r["variant_over_main_sd"])
                                                                           for c, r in res["cells"].items() if r["new_share"] > 0.02))
    res["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(HERE, "jpsi_kernel_pass.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
