# -*- coding: utf-8 -*-
"""Second run of the network sandbox: the same network with a smoothness prior in function space.

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.

Run 1 (nw_train.py, nw_train.json): with noise at the data's size the network fitted the noise.  Its chi2 on the rows
was 2,679 to 2,813 where the binned map (184 directions) has about 3,400 to 3,600; its O correlated with the truth at
0.42 to 0.46 on the fine grid (0.91 to 0.92 without noise); it invented a charge-even field (rms(E) / rms(O) = 0.67,
truth 0); and the bin-averaged O moved between seeds by 0.41 of the bin error (median).  The prior of run 1 held only
the averages over the 8 x 12 bins; structure finer than the rows was free, and a row's prediction (an average of the
field over that row's muons) can be moved through it.

Here the prior also holds differences between neighbouring points of the fine grid (48 x 96): a field with prior
scale sigma and correlation length ell changes by about sigma * step / ell between neighbours, so
    penalty = sum over neighbours of ( difference / (sigma * step / ell) )^2 ,
for E and O, in eta (step 0.1) and in phi (step 2 pi / 96, periodic).  ell is given in units of a row's bin
(0.6 in eta, 30 degrees in phi): ELL = 1 means "smooth on the scale the rows resolve".  Everything else is run 1's.

Written before the run (2026-12-03, after run 1 was read; probability):
  S1 (0.7)  M1, ELL = 1: the rows' chi2 rises above 3,300 (run 1: about 2,740): the noise fit through sub-row
            structure is gone.
  S2 (0.6)  M1, ELL = 1: correlation of O with the truth on the fine grid above 0.7 (run 1: 0.44), and
            rms(E) / rms(O) below 0.2 (run 1: 0.67).
  S3 (0.6)  M1, ELL = 1: seed spread of the bin-averaged O below 0.3 of the binned map's bin error (median).
  S4 (0.5)  D, ELL = 1: the network's chi2 within 5 percent of the binned map's with the same bin prior (3,607.5).
usage: python -B nw_smooth.py -> nw_smooth.json, nw_smooth_fields.npz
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

M, DEV, NE, NP = T.M, T.DEV, T.NE, T.NP
SEEDS = (11, 12, 13)
RUNS = (("M1", 1.0), ("M1", 2.0), ("D", 1.0))


def smooth_penalty(P, net, ell):
    E, O = P.grid_fields(net)
    eta_c = -2.4 + (np.arange(48) + 0.5) * 0.1
    sO = torch.as_tensor(np.where(np.abs(eta_c) < 1.2, 2e-3, 8e-3), device=DEV, dtype=torch.float64)[:, None]
    sE = torch.full_like(sO, 2e-3)
    le, lp = 0.6 * ell, (np.pi / 6.0) * ell
    de, dp = 0.1, 2.0 * np.pi / 96.0
    pen = 0.0
    for F, s in ((E, sE), (O, sO)):
        s_mid = 0.5 * (s[1:] + s[:-1])
        pen = pen + torch.sum(((F[1:] - F[:-1]) / (s_mid * de / le)) ** 2)
        pen = pen + torch.sum(((F - torch.roll(F, 1, dims=1)) / (s * dp / lp)) ** 2)
    return pen


def train(P, y, seed, ell, steps=T.STEPS):
    torch.manual_seed(int(seed))
    net = T.Net(seed).to(DEV)
    yd = P.demean(torch.as_tensor(y, device=DEV, dtype=torch.float64))

    def total():
        chi, prior = P.loss(net, yd)
        return chi, prior, smooth_penalty(P, net, ell)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    for _ in range(steps):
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
        E, O = P.grid_fields(net)
    return float(c_), float(p_), float(s_), E.cpu().numpy(), O.cpu().numpy()


def main():
    t0 = time.time()
    P = T.Problem()
    R = P.R
    cmap = np.load(os.path.join(T.ROOT, r"D:\otus_program_data\otus_fastsim\artifacts", "b0s_contwidth_v1.npz"))["cmap"].astype(float)
    y_m = R.cols["lam"]
    fb = R.fit(R.Amap, y=y_m)
    T_ = np.eye(NP) - 1.0 / NP
    NB = M.NB
    sd_bin_c = np.sqrt(np.array([np.diag(T_ @ fb["cov"][NB + r * NP:NB + (r + 1) * NP, NB + r * NP:NB + (r + 1) * NP] @ T_) for r in range(NE)]))
    rng = np.random.default_rng(20261236)                      # the same noise draw as run 1's M1
    worlds = {"M1": y_m + rng.standard_normal(R.n) * np.sqrt(R.e2), "D": R.y + R.cols["lam"]}
    with torch.no_grad():
        true_pen = {}
    out = {"label": "probe, sandbox; numbers not to be quoted", "runs": {}}
    fields = {}
    for wname, ell in RUNS:
        key = "%s_ell%g" % (wname, ell)
        runs = []
        for seed in SEEDS:
            chi, prior, smooth, E, O = train(P, worlds[wname], seed, ell)
            runs.append({"seed": seed, "chi2": chi, "prior": prior, "smooth": smooth})
            fields[(key, seed)] = (E, O)
            print("  %s seed %d: chi2 %.1f, bin prior %.1f, smoothness %.1f   %.0f s" % (key, seed, chi, prior, smooth, time.time() - t0), flush=True)
        Os = np.stack([fields[(key, s)][1] for s in SEEDS])
        Es = np.stack([fields[(key, s)][0] for s in SEEDS])
        Oc = Os - Os.mean(axis=2, keepdims=True)
        Ob_s = np.stack([T.binned_of(o) for o in Os])
        Ob_c = Ob_s - Ob_s.mean(axis=2, keepdims=True)
        sp_bin, sp_fine = Ob_c.std(axis=0, ddof=1), Oc.std(axis=0, ddof=1)
        rec = {"runs": runs, "chi2_mean": float(np.mean([r["chi2"] for r in runs])),
               "seed_spread_bin_over_error_median": float(np.median(sp_bin / sd_bin_c)), "seed_spread_bin_over_error_max": float(np.max(sp_bin / sd_bin_c)),
               "seed_spread_fine_share_above_0p3": float(np.mean(sp_fine / np.repeat(np.repeat(sd_bin_c, 6, axis=0), 8, axis=1) > 0.3)),
               "rms_E_over_rms_O": float(np.sqrt(np.mean((Es - Es.mean(axis=2, keepdims=True)) ** 2)) / np.sqrt(np.mean(Oc ** 2)))}
        line = "  %s: chi2 mean %.1f ; seed spread of the bin-averaged O / bin error: median %.2f, max %.2f ; fine grid share above 0.3: %.2f ; rms(E) / rms(O) %.3f" % (
            key, rec["chi2_mean"], rec["seed_spread_bin_over_error_median"], rec["seed_spread_bin_over_error_max"], rec["seed_spread_fine_share_above_0p3"], rec["rms_E_over_rms_O"])
        if wname == "M1":
            inner = np.abs(-2.4 + (np.arange(48) + 0.5) * 0.1) < 1.2
            rec.update({"corr_fine": [T.corr(fields[(key, s)][1], cmap)[0] for s in SEEDS], "rms_diff_over_truth": [T.corr(fields[(key, s)][1], cmap)[1] for s in SEEDS],
                        "corr_fine_inner": [T.corr(fields[(key, s)][1][inner], cmap[inner])[0] for s in SEEDS],
                        "corr_fine_outer": [T.corr(fields[(key, s)][1][~inner], cmap[~inner])[0] for s in SEEDS],
                        "corr_binned": [T.corr(T.binned_of(fields[(key, s)][1]), T.binned_of(cmap))[0] for s in SEEDS]})
            line += " ; O against the truth, fine grid: %s (inside %s, beyond %s), rms difference / truth %s ; at 8 x 12: %s" % (
                " ".join("%.3f" % v for v in rec["corr_fine"]), " ".join("%.3f" % v for v in rec["corr_fine_inner"]), " ".join("%.3f" % v for v in rec["corr_fine_outer"]),
                " ".join("%.3f" % v for v in rec["rms_diff_over_truth"]), " ".join("%.4f" % v for v in rec["corr_binned"]))
        print(line, flush=True)
        out["runs"][key] = rec
    # what the smoothness prior charges the TRUTH (cmap itself) at ELL = 1: a prior that the truth violates badly is the wrong prior
    class Truth:
        def __call__(self, eta, phi):
            ie = torch.clamp(torch.floor((eta + 2.4) / 0.1).long(), 0, 47)
            jp = torch.clamp(torch.floor((phi + np.pi) / (2 * np.pi / 96)).long(), 0, 95)
            z = torch.zeros_like(eta)
            return z, torch.as_tensor(cmap, device=DEV, dtype=torch.float32)[ie, jp]
    with torch.no_grad():
        out["truth_smoothness_penalty_ell1"] = float(smooth_penalty(P, Truth(), 1.0))
    print("  the truth (cmap) itself is charged %.0f by the smoothness prior at ELL = 1 (%d difference terms)" % (out["truth_smoothness_penalty_ell1"], 2 * 2 * 48 * 96))
    m1, d1 = out["runs"]["M1_ell1"], out["runs"]["D_ell1"]
    tests = {"S1": bool(m1["chi2_mean"] > 3300.0), "S2": bool(min(m1["corr_fine"]) > 0.7 and m1["rms_E_over_rms_O"] < 0.2),
             "S3": bool(m1["seed_spread_bin_over_error_median"] < 0.3), "S4": bool(abs(d1["chi2_mean"] / 3607.5 - 1.0) < 0.05)}
    out["tests"], out["wall_s"] = tests, time.time() - t0
    print("\n", tests, " %.0f s" % (time.time() - t0))
    np.savez(os.path.join(HERE, "nw_smooth_fields.npz"), **{"%s_%d_%s" % (k, s, n): fields[(k, s)][i] for (k, s) in fields for i, n in ((0, "E"), (1, "O"))})
    with open(os.path.join(HERE, "nw_smooth.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
