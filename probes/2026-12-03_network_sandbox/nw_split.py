# -*- coding: utf-8 -*-
"""Fourth run of the network sandbox: does the held-out share matter?  (Ziqing 2026-12-03: "8 比 2、7 比 3 这样?")

Label: probe, sandbox; my check (Fable).  Closed world (world M), no real data.  Numbers not to be quoted.

The strength of the smoothness prior (its correlation length ELL) is chosen on held-out rows.  Run 3 used two
independent copies of the full data's size.  A real analysis has one data set and must split it: a share f of the
pairs to train on, 1 - f to choose with.  Here: f = 0.5, 0.7, 0.8.

Emulation of a split in the closed world: the training rows carry noise of the data's size divided by sqrt(f) and
enter the loss with weight f; the held-out rows carry noise divided by sqrt(1 - f) and are scored with weight 1 - f.
(Splitting the pairs at random does exactly this to the rows' means.)  For each f and each of three repetitions:
train along the path ELL = 0.5, 0.25, 0.125, 0.0625 (one network, warm-started from the previous ELL, strongest prior
first), score every ELL on the held-out rows, take the smallest.  Separately, per repetition, a path on a full-size
noisy copy: what the final training (all the data, at the chosen ELL) would give, read against the truth.

Written before the run (2026-12-03; probability):
  SP1 (0.6)  the three shares choose the same ELL or neighbouring ELLs of the scan in every repetition.
  SP2 (0.6)  the full-data estimate at the ELL chosen by any share is within 0.01 in fine-grid correlation of the
             best ELL of that repetition (the one the truth would pick).
  SP3 (0.5)  the 50/50 split never chooses a smaller ELL (less smooth) than the 80/20 split in the same repetition.
usage: python -B nw_split.py -> nw_split.json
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

M, DEV, NE, NP = T.M, T.DEV, T.NE, T.NP
ELLS = (0.5, 0.25, 0.125, 0.0625)
FRACS = (0.5, 0.7, 0.8)
REPS = (0, 1, 2)
SEED = 11


def objective(P, net, yd, wscale, ell):
    pred = P.demean(P.rows_of(net))
    chi = wscale * torch.sum(P.wr * (yd - pred) ** 2)
    E, O = P.grid_fields(net)
    Eb, Ob = E.reshape(NE, 6, NP, 8).mean(dim=(1, 3)), O.reshape(NE, 6, NP, 8).mean(dim=(1, 3))
    prior = torch.sum((Eb / P.scale_E) ** 2) + torch.sum((Ob / P.scale_O) ** 2)
    return chi, prior, S.smooth_penalty(P, net, ell)


def path(P, y, wscale):
    """One network along ELLS (warm start).  Returns {ell: (row predictions, O on the fine grid, E, chi2)}."""
    torch.manual_seed(SEED)
    net = T.Net(SEED).to(DEV)
    yd = P.demean(torch.as_tensor(y, device=DEV, dtype=torch.float64))
    out = {}
    for i, ell in enumerate(ELLS):
        if i == 0:
            opt = torch.optim.Adam(net.parameters(), lr=3e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=T.STEPS, eta_min=1e-4)
            for _ in range(T.STEPS):
                opt.zero_grad(set_to_none=True)
                c_, p_, s_ = objective(P, net, yd, wscale, ell)
                (c_ + p_ + s_).backward()
                opt.step()
                sched.step()
        lb = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=(T.LBFGS_ITERS if i == 0 else 300), history_size=50,
                               tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe")

        def closure():
            lb.zero_grad(set_to_none=True)
            c_, p_, s_ = objective(P, net, yd, wscale, ell)
            (c_ + p_ + s_).backward()
            return c_ + p_ + s_
        lb.step(closure)
        with torch.no_grad():
            c_, _, _ = objective(P, net, yd, wscale, ell)
            E, O = P.grid_fields(net)
            out[ell] = (P.demean(P.rows_of(net)).clone(), O.cpu().numpy(), E.cpu().numpy(), float(c_))
    return out


def main():
    t0 = time.time()
    P = T.Problem()
    R = P.R
    cmap = np.load(os.path.join(T.ROOT, r"D:\otus_program_data\otus_fastsim\artifacts", "b0s_contwidth_v1.npz"))["cmap"].astype(float)
    y_m, sig = R.cols["lam"], np.sqrt(R.e2)
    out = {"label": "probe, sandbox; closed world", "ells": list(ELLS), "fracs": list(FRACS), "reps": {}}
    for rep in REPS:
        rng = np.random.default_rng(20261240 + rep)
        full = path(P, y_m + rng.standard_normal(R.n) * sig, 1.0)
        truth = {str(e): {"corr_fine": T.corr(full[e][1], cmap)[0], "rms_diff_over_truth": T.corr(full[e][1], cmap)[1],
                          "corr_binned": T.corr(T.binned_of(full[e][1]), T.binned_of(cmap))[0], "chi2_train": full[e][3]} for e in ELLS}
        oracle = max(ELLS, key=lambda e: truth[str(e)]["corr_fine"])
        rec = {"full": truth, "oracle_ell": oracle, "splits": {}}
        print("rep %d  full-size copy: fine-grid correlation with the truth per ELL %s ; best %g   (%.0f s)"
              % (rep, " ".join("%g: %.3f" % (e, truth[str(e)]["corr_fine"]) for e in ELLS), oracle, time.time() - t0), flush=True)
        for f in FRACS:
            yA = y_m + rng.standard_normal(R.n) * sig / np.sqrt(f)
            yB = y_m + rng.standard_normal(R.n) * sig / np.sqrt(1.0 - f)
            tr = path(P, yA, f)
            ydB = P.demean(torch.as_tensor(yB, device=DEV, dtype=torch.float64))
            val = {e: float((1.0 - f) * torch.sum(P.wr * (ydB - tr[e][0]) ** 2)) for e in ELLS}
            chosen = min(ELLS, key=lambda e: val[e])
            rec["splits"][str(f)] = {"val": {str(e): val[e] for e in ELLS}, "chosen": chosen,
                                     "final_corr_fine": truth[str(chosen)]["corr_fine"], "final_rms_diff": truth[str(chosen)]["rms_diff_over_truth"]}
            print("   train share %.1f: held-out chi2 per ELL %s -> chooses %g ; the full-data estimate there: correlation %.3f (best %.3f)   (%.0f s)"
                  % (f, " ".join("%g: %.1f" % (e, val[e]) for e in ELLS), chosen, truth[str(chosen)]["corr_fine"], truth[str(oracle)]["corr_fine"], time.time() - t0), flush=True)
        out["reps"][str(rep)] = rec
    idx = {e: i for i, e in enumerate(ELLS)}
    ch = lambda rep, f: out["reps"][str(rep)]["splits"][str(f)]["chosen"]
    sp1 = all(max(idx[ch(r, f)] for f in FRACS) - min(idx[ch(r, f)] for f in FRACS) <= 1 for r in REPS)
    sp2 = all(out["reps"][str(r)]["full"][str(out["reps"][str(r)]["oracle_ell"])]["corr_fine"] - out["reps"][str(r)]["splits"][str(f)]["final_corr_fine"] < 0.01
              for r in REPS for f in FRACS)
    sp3 = all(ch(r, 0.5) >= ch(r, 0.8) for r in REPS)
    out["tests"] = {"SP1": bool(sp1), "SP2": bool(sp2), "SP3": bool(sp3)}
    out["wall_s"] = time.time() - t0
    print("\n", out["tests"], " %.0f s" % (time.time() - t0))
    with open(os.path.join(HERE, "nw_split.json"), "w", encoding="utf-8") as f_:
        json.dump(out, f_, indent=1)


if __name__ == "__main__":
    main()
