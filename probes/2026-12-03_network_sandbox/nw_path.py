# -*- coding: utf-8 -*-
"""Third run of the network sandbox: how strong must the smoothness prior be, and can data choose it?

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.

Run 1 (nw_train.py): prior on the bin averages only -> the network fits the noise (rows' chi2 about 2,740 where about
3,400 to 3,600 is expected; O against the truth 0.44 on the fine grid).
Run 2 (nw_smooth.py, stopped after two trainings): a smoothness prior with correlation length ELL = 1 row is too
strong: chi2 4,854.6 and 4,855.9 (the two seeds agree to 1.3).  The truth itself is not that smooth.
Here ELL is scanned and chosen WITHOUT the truth: the network is trained on one noisy copy of the pseudo-rows and its
chi2 is evaluated on a second, independent noisy copy of the same rows (what "train on half of the data, test on the
other half" does on real data).  The ELL with the smallest validation chi2 is taken.  The binned map (ridge with the
same bin prior) is put through the same test.

Written before the run (2026-12-03; probability):
  Q1 (0.6)  the validation chi2 has its minimum at an interior ELL of the scan (0.5, 0.25 or 0.125).
  Q2 (0.5)  at that ELL the network's validation chi2 is below the binned map's.
  Q3 (0.6)  at that ELL the network's O correlates with the truth above 0.7 on the fine grid, and rms(E) / rms(O) < 0.2.
  Q4 (0.6)  at that ELL the two seeds' bin-averaged O differ by less than 0.3 of the binned map's bin error (median).
usage: python -B nw_path.py -> nw_path.json, nw_path_fields.npz
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nw_train as T  # noqa: E402
import nw_smooth as S  # noqa: E402

M, DEV, NE, NP, NB = T.M, T.DEV, T.NE, T.NP, T.M.NB
ELLS = (1.0, 0.5, 0.25, 0.125, 0.0625)
SEEDS = (11, 12)


def fit(P, y, seed, ell):
    torch.manual_seed(int(seed))
    net = T.Net(seed).to(DEV)
    yd = P.demean(torch.as_tensor(y, device=DEV, dtype=torch.float64))

    def total():
        chi, prior = P.loss(net, yd)
        return chi, prior, S.smooth_penalty(P, net, ell)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=T.STEPS, eta_min=1e-4)
    for _ in range(T.STEPS):
        opt.zero_grad(set_to_none=True)
        c_, p_, s_ = total()
        (c_ + p_ + s_).backward()
        opt.step()
        sched.step()
    lb = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=T.LBFGS_ITERS, history_size=50, tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def closure():
        lb.zero_grad(set_to_none=True)
        c_, p_, s_ = total()
        (c_ + p_ + s_).backward()
        return c_ + p_ + s_
    lb.step(closure)
    with torch.no_grad():
        c_, p_, s_ = total()
        pred = P.demean(P.rows_of(net))
        E, O = P.grid_fields(net)
    return {"chi2": float(c_), "prior": float(p_), "smooth": float(s_), "pred": pred, "E": E.cpu().numpy(), "O": O.cpu().numpy()}


def chi_on(P, pred, y):
    yd = P.demean(torch.as_tensor(y, device=DEV, dtype=torch.float64))
    return float(torch.sum(P.wr * (yd - pred) ** 2))


def main():
    t0 = time.time()
    P = T.Problem()
    R = P.R
    cmap = np.load(os.path.join(T.ROOT, r"D:\otus_program_data\otus_fastsim\artifacts", "b0s_contwidth_v1.npz"))["cmap"].astype(float)
    y_m = R.cols["lam"]
    sig = np.sqrt(R.e2)
    yA = y_m + np.random.default_rng(20261236).standard_normal(R.n) * sig          # run 1's M1 draw
    yB = y_m + np.random.default_rng(20261237).standard_normal(R.n) * sig          # the validation copy
    # the binned map through the same test (ridge with the bin prior)
    Pm = np.diag(1.0 / M.SCALE ** 2)
    AwA, ywA = R.white(R.Amap, yA)
    _, ywB = R.white(R.Amap, yB)
    xb = np.linalg.solve(AwA.T @ AwA + Pm, AwA.T @ ywA)
    binned = {"chi2_train": float(np.sum((ywA - AwA @ xb) ** 2)), "chi2_val": float(np.sum((ywB - AwA @ xb) ** 2))}
    fb = R.fit(R.Amap, y=y_m)
    T_ = np.eye(NP) - 1.0 / NP
    sd_bin_c = np.sqrt(np.array([np.diag(T_ @ fb["cov"][NB + r * NP:NB + (r + 1) * NP, NB + r * NP:NB + (r + 1) * NP] @ T_) for r in range(NE)]))
    ObA = xb[NB:].reshape(NE, NP)
    binned["corr_fine"] = T.corr(np.repeat(np.repeat(ObA, 6, axis=0), 8, axis=1), cmap)[0]
    binned["corr_binned"] = T.corr(ObA, T.binned_of(cmap))[0]
    print("rows %d, offset groups %d (n - G = %d)" % (R.n, R.G, R.n - R.G))
    print("binned map (ridge): chi2 on the training copy %.1f, on the validation copy %.1f ; O against the truth: fine grid %.3f, at 8 x 12 %.4f"
          % (binned["chi2_train"], binned["chi2_val"], binned["corr_fine"], binned["corr_binned"]), flush=True)
    out = {"label": "probe, sandbox; numbers not to be quoted", "n_minus_G": int(R.n - R.G), "binned": binned, "ells": {}}
    fields = {}
    for ell in ELLS:
        rs = []
        for seed in SEEDS:
            f = fit(P, yA, seed, ell)
            val = chi_on(P, f["pred"], yB)
            c_f, r_f = T.corr(f["O"], cmap)
            Ec = f["E"] - f["E"].mean(axis=1, keepdims=True)
            Oc = f["O"] - f["O"].mean(axis=1, keepdims=True)
            rs.append({"seed": seed, "chi2_train": f["chi2"], "chi2_val": val, "smooth": f["smooth"], "prior": f["prior"], "corr_fine": c_f,
                       "rms_diff_over_truth": r_f, "corr_binned": T.corr(T.binned_of(f["O"]), T.binned_of(cmap))[0],
                       "rms_E_over_rms_O": float(np.sqrt(np.mean(Ec ** 2)) / np.sqrt(np.mean(Oc ** 2)))})
            fields[(ell, seed)] = (f["E"], f["O"])
        a, b = (T.binned_of(fields[(ell, s)][1]) for s in SEEDS)
        d = (a - a.mean(axis=1, keepdims=True)) - (b - b.mean(axis=1, keepdims=True))
        spread = float(np.median(np.abs(d) / np.sqrt(2.0) / sd_bin_c))
        out["ells"][str(ell)] = {"runs": rs, "seed_spread_bin_over_error_median": spread, "chi2_val_mean": float(np.mean([r["chi2_val"] for r in rs]))}
        print("ELL %-7g train %s  validation %s  | O against the truth, fine grid %s, at 8 x 12 %s | rms(E)/rms(O) %s | two seeds' bin-averaged O: %.2f of the bin error  (%.0f s)"
              % (ell, " ".join("%.1f" % r["chi2_train"] for r in rs), " ".join("%.1f" % r["chi2_val"] for r in rs), " ".join("%.3f" % r["corr_fine"] for r in rs),
                 " ".join("%.4f" % r["corr_binned"] for r in rs), " ".join("%.3f" % r["rms_E_over_rms_O"] for r in rs), spread, time.time() - t0), flush=True)
    best = min(ELLS, key=lambda e: out["ells"][str(e)]["chi2_val_mean"])
    b = out["ells"][str(best)]
    out["best_ell"] = best
    print("smallest validation chi2 at ELL = %g: %.1f (binned map %.1f)" % (best, b["chi2_val_mean"], binned["chi2_val"]))
    # the data's rows at the chosen ELL (no validation copy exists for the data in this sandbox)
    yD = R.y + R.cols["lam"]
    dr = []
    for seed in SEEDS:
        f = fit(P, yD, seed, best)
        Ec, Oc = f["E"] - f["E"].mean(axis=1, keepdims=True), f["O"] - f["O"].mean(axis=1, keepdims=True)
        dr.append({"seed": seed, "chi2": f["chi2"], "smooth": f["smooth"], "prior": f["prior"], "rms_E_over_rms_O": float(np.sqrt(np.mean(Ec ** 2)) / np.sqrt(np.mean(Oc ** 2)))})
        fields[("D", seed)] = (f["E"], f["O"])
    a, b2 = (T.binned_of(fields[("D", s)][1]) for s in SEEDS)
    d = (a - a.mean(axis=1, keepdims=True)) - (b2 - b2.mean(axis=1, keepdims=True))
    out["D"] = {"ell": best, "runs": dr, "seed_spread_bin_over_error_median": float(np.median(np.abs(d) / np.sqrt(2.0) / sd_bin_c)), "binned_same_prior_chi2": 3607.5}
    print("data at ELL = %g: chi2 %s (binned map with the same bin prior 3607.5); rms(E)/rms(O) %s ; two seeds' bin-averaged O: %.2f of the bin error"
          % (best, " ".join("%.1f" % r["chi2"] for r in dr), " ".join("%.3f" % r["rms_E_over_rms_O"] for r in dr), out["D"]["seed_spread_bin_over_error_median"]))
    tests = {"Q1": bool(best in (0.5, 0.25, 0.125)), "Q2": bool(b["chi2_val_mean"] < binned["chi2_val"]),
             "Q3": bool(min(r["corr_fine"] for r in b["runs"]) > 0.7 and max(r["rms_E_over_rms_O"] for r in b["runs"]) < 0.2),
             "Q4": bool(b["seed_spread_bin_over_error_median"] < 0.3)}
    out["tests"], out["wall_s"] = tests, time.time() - t0
    print("\n", tests, " %.0f s" % (time.time() - t0))
    np.savez(os.path.join(HERE, "nw_path_fields.npz"), **{("ell%g_%d_%s" % (k, s, n) if k != "D" else "D_%d_%s" % (s, n)): fields[(k, s)][i]
                                                           for (k, s) in fields for i, n in ((0, "E"), (1, "O"))})
    with open(os.path.join(HERE, "nw_path.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
