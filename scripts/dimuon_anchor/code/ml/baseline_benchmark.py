"""Benchmark table for the fast simulator: several baselines, one protocol.

The review asked for comparisons on the same samples, the same bins, the same
degrees of freedom and the same width estimator, with an uncertainty on the
difference. This produces that as one table.

DESIGN NOTE
    Instead of writing new sampling code for each baseline, every analytic
    baseline is expressed as a POINT in the parameter space of the family that
    `rochester_baseline.masses` already implements,

        sigma_rel(pt, eta) = sqrt(a(eta)^2 + (b*pt)^2),  a(eta) = a0 (1 + s eta^2)

    so the tested code path is identical for all of them:

        identity    a0 -> 0, b = 0                 (no smearing)
        constant    b = s = 0                      (one width for every muon)
        roch-lite   s = 0                          (a (+) b*pT, no eta dependence)
        roch-full   all five free                  (a0, s, b, sigma_eta, sigma_phi)

    The `lookup` row is not a fit at all: each held-out cell borrows the measured
    sigma of the nearest J/psi cell. It is the anchor table applied with no model,
    and it is the row a model has to beat.

Run:  python code/ml/baseline_benchmark.py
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

from ml.rochester_baseline import (  # noqa: E402
    BAND, N_TRUTH, TOL, anchor_bins, loss_of, losses, truth_binned,
)

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "baseline_benchmark.json"
PARAM_COUNT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "param_count_v26.json"
CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v26_meanlim.pt"
BUFFER_KEYS = {"mu_max", "sig_lo", "sig_hi", "scale_ladder", "sig_init", "f_tail_max"}
NEU = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "v26_meanlim" / "hist_validation.json"
ROCH = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "rochester_baseline.json"
ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])

P_IDENTITY = np.array([1e-6, 0.0, 0.0, 0.0, 0.0])


def evaluate(bins, tb, p):
    """Per-region rows (k, sigma_sim, mu_sim, sigma_meas, mu_meas) via losses()."""
    return {reg: losses(reg, bins[reg], tb[reg], p, np.random.default_rng(11))
            for reg in ("jpsi", "psi2s", "ups1s")}


def network_params() -> int:
    """Trainable parameter count of the delivered response network.

    The fixed bound buffers in the checkpoint state dict are not trained; they are
    counted separately in results/ml/param_count_v26.json. If that file is absent,
    count from the checkpoint with the same rule.
    """
    if PARAM_COUNT.exists():
        return int(json.loads(PARAM_COUNT.read_text(encoding="utf-8"))["n_trainable"])
    import torch
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    return int(sum(v.numel() for k, v in ck["state_dict"].items() if k not in BUFFER_KEYS))


def score(rows, common=None):
    oos = [(reg, x) for reg in ("psi2s", "ups1s") for x in rows.get(reg, [])]
    ins = [("jpsi", x) for x in rows.get("jpsi", [])]
    if common is not None:
        oos = [x for x in oos if x[1][0] in common.get(x[0], set())]
        ins = [x for x in ins if x[1][0] in common.get("jpsi", set())]
    oos = [x for _, x in oos]
    ins = [x for _, x in ins]
    # the paper's band is |ratio - 1| <= BAND; the log band is reported alongside only
    # so that the two conventions can be compared, never as the headline count
    dev = np.array([abs(ss / sm - 1.0) for _, ss, _, sm, _ in oos]) if oos else np.zeros(0)
    lr = np.array([abs(np.log(ss / sm)) for _, ss, _, sm, _ in oos]) if oos else np.zeros(0)
    devi = np.array([abs(ss / sm - 1.0) for _, ss, _, sm, _ in ins]) if ins else np.zeros(0)
    return {"n_params": 0, "oos_n": int(dev.size),
            "oos_pass": int(np.sum(dev <= BAND)) if dev.size else 0,
            "oos_pass_frac": float(np.mean(dev <= BAND)) if dev.size else 0.0,
            "oos_pass_log_band": int(np.sum(lr <= TOL)) if lr.size else 0,
            "median_abs_log": float(np.median(lr)) if lr.size else float("nan"),
            "mean_log_sq": float(np.mean(lr ** 2)) if lr.size else float("nan"),
            "in_sample_pass": int(np.sum(devi <= BAND)) if devi.size else 0,
            "in_sample_n": int(devi.size)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--maxiter", type=int, default=700,
                    help="Nelder-Mead iteration cap per nested fit (default: 700)")
    ap.add_argument("--n-truth", type=int, default=N_TRUTH,
                    help=f"truth pairs per resonance (default: {N_TRUTH})")
    args = ap.parse_args(argv)
    bins = {r: anchor_bins(r) for r in ("jpsi", "psi2s", "ups1s")}
    tb = {r: truth_binned(r, args.n_truth) for r in ("jpsi", "psi2s", "ups1s")}
    print("bins:", {r: len(bins[r]) for r in bins})

    def fit_on_jpsi(p0, free):
        def obj(x):
            p = np.array(p0, dtype=float)
            p[free] = x
            if p[0] <= 0 or p[2] < 0 or p[3] < 0 or p[4] < 0:
                return 1e9
            rows = losses("jpsi", bins["jpsi"], tb["jpsi"], p, np.random.default_rng(11))
            return loss_of(rows) if rows else 1e9
        r = optimize.minimize(obj, np.array(p0, dtype=float)[free], method="Nelder-Mead",
                              options={"maxiter": args.maxiter, "xatol": 1e-8, "fatol": 1e-10})
        p = np.array(p0, dtype=float)
        p[free] = r.x
        return p, float(r.fun)

    print("\nfitting the nested baselines on the 12 J/psi anchors ...")
    p_const, l_const = fit_on_jpsi([0.009, 0.0, 0.0, 3e-4, 1e-4], [0, 3, 4])
    print(f"  constant  a0={p_const[0]:.4g}  loss/bin {l_const:.5f}")
    p_lite, l_lite = fit_on_jpsi([0.009, 0.0, 3.4e-4, 3e-4, 1e-4], [0, 2, 3, 4])
    print(f"  roch-lite a0={p_lite[0]:.4g} b={p_lite[2]:.4g}  loss/bin {l_lite:.5f}")
    roch = json.loads(ROCH.read_text(encoding="utf-8"))["params"]
    p_full = np.array([roch["a0"], roch["eta_slope"], roch["b_per_GeV"],
                       roch["sigma_eta"], roch["sigma_phi"]])
    rows_full = evaluate(bins, tb, p_full)
    print(f"  roch-full (fitted artifact)  loss/bin {loss_of(rows_full['jpsi']):.5f}")

    js = dict(bins["jpsi"])
    rows_lookup = {}
    for reg in ("jpsi", "psi2s", "ups1s"):
        rows_lookup[reg] = []
        for k, (sm, mu) in bins[reg].items():
            if k not in tb[reg]:
                continue
            ce = 0.5 * (ETA_EDGES[k[0]] + ETA_EDGES[k[0] + 1])
            cp = 0.5 * (PT_EDGES[k[1]] + PT_EDGES[k[1] + 1])
            best = min(js, key=lambda q: (0.5 * (ETA_EDGES[q[0]] + ETA_EDGES[q[0] + 1]) - ce) ** 2
                       + ((0.5 * (PT_EDGES[q[1]] + PT_EDGES[q[1] + 1]) - cp) / 20.0) ** 2)
            rows_lookup[reg].append((k, js[best][0], mu, sm, mu))

    neu = json.loads(NEU.read_text(encoding="utf-8"))
    rows_neu = {}
    for reg, blk in neu["regions"].items():
        rows_neu[reg] = [((r["ieta"], r["ipt"]), r["sigma_sim_MeV"], 0.0,
                          r["sigma_data_MeV"], 0.0) for r in blk.get("rows", [])]

    methods = [
        ("identity",  evaluate(bins, tb, P_IDENTITY), 0),
        ("constant",  evaluate(bins, tb, p_const), 3),
        ("roch-lite", evaluate(bins, tb, p_lite), 4),
        ("roch-full", rows_full, 5),
        ("lookup",    rows_lookup, 12),
        ("neural",    rows_neu, network_params()),
    ]

    method_rows = {name: rows for name, rows, _ in methods}
    common = {}
    for reg in ("jpsi", "psi2s", "ups1s"):
        sets = [{x[0] for x in rows.get(reg, [])} for rows in method_rows.values()]
        common[reg] = sorted(set.intersection(*sets)) if sets else []
    print("\ncommon cells:", {r: len(common[r]) for r in common})

    table = {}
    print(f"\n{'method':11s} {'params':>7s} {'OOS pass':>10s} {'median':>8s} "
          f"{'mean log2':>10s} {'in-sample':>10s}")
    for name, rows, npar in methods:
        s = score(rows, common); s["n_params"] = npar
        table[name] = s
        print(f"{name:11s} {npar:7d} {s['oos_pass']:2d}/{s['oos_n']:<2d} "
              f"({s['oos_pass_frac']*100:4.0f}%) {s['median_abs_log']:8.4f} "
              f"{s['mean_log_sq']:10.5f} {s['in_sample_pass']:2d}/{s['in_sample_n']:<2d}")

    best = max((k for k in table if k != "identity"),
               key=lambda k: (table[k]["oos_pass_frac"], -table[k]["mean_log_sq"]))
    print(f"\n  best (excluding identity): {best}")
    print(f"  neural vs lookup: pass {table['neural']['oos_pass_frac']*100:.0f}% vs "
          f"{table['lookup']['oos_pass_frac']*100:.0f}%")

    def cellmap(rows):
        out = {}
        for reg in ("jpsi", "psi2s", "ups1s"):
            for k, ss, _, sm, _ in rows.get(reg, []):
                if k in common[reg]:
                    out[(reg, k)] = (abs(ss / sm - 1.0) <= BAND,
                                     abs(np.log(ss / sm)))
        return out

    cells = {name: cellmap(rows) for name, rows, _ in methods}
    oos_cells = [(reg, k) for reg in ("psi2s", "ups1s") for k in common[reg]]
    rng = np.random.default_rng(20261027)
    d_pass, d_mse = [], []
    for _ in range(4000):
        idx = rng.integers(0, len(oos_cells), len(oos_cells))
        samp = [oos_cells[i] for i in idx]
        def stat(name):
            ps = [cells[name][c][0] for c in samp]
            lr = np.array([cells[name][c][1] for c in samp])
            return float(np.mean(ps)), float(np.mean(lr ** 2))
        pn, mn = stat("neural")
        pf, mf = stat(best)
        d_pass.append(pn - pf)
        d_mse.append(mn - mf)
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    paired = {
        "family": best,
        "n_cells": len(oos_cells),
        "delta_pass_fraction_neural_minus_family": {
            "median": float(np.median(d_pass)), "ci95": q(d_pass),
            "fraction_neural_better": float(np.mean(np.array(d_pass) > 0))},
        "delta_mean_log_sq_neural_minus_family": {
            "median": float(np.median(d_mse)), "ci95": q(d_mse),
            "fraction_neural_better": float(np.mean(np.array(d_mse) < 0))},
    }
    print("paired bootstrap:", json.dumps(paired, indent=1))

    rep = {"table": table, "best": best,
           "band": "|sigma_sim/sigma_data - 1| <= 0.10 (the paper's convention)",
           "common_cells": {r: len(common[r]) for r in common},
           "common_note": ("all rows are scored on the intersection of the cells each row "
                           "covers: 20 out-of-sample (10 psi2s + 10 ups1s) and 14 in-sample "
                           "J/psi cells. The old table mixed 21-cell analytic rows with a "
                           "20-cell neural row."),
           "paired_bootstrap": paired,
           "protocol": ("every analytic row is a point in the parameter space of "
                        "sigma_rel = sqrt(a(eta)^2+(b pT)^2), a(eta)=a0(1+s eta^2), fitted "
                        "on the 12 usable J/psi anchors and evaluated on the common held-out "
                        "cells with the same soft-window width estimator"),
           "lookup_note": ("lookup borrows the nearest J/psi anchor instead of fitting; it is "
                           "the anchor table applied with no model and is the row a model "
                           "must beat"),
           "identity_note": "a0 = 1e-6, so sigma_sim is effectively zero; shows the scale",
           "cells": {name: {reg: [{"ieta": k[0], "ipt": k[1],
                                   "pass": cells[name][(reg, k)][0],
                                   "abs_log_ratio": cells[name][(reg, k)][1]}
                                  for k in common[reg]]
                            for reg in ("jpsi", "psi2s", "ups1s")}
                     for name in cells}}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
