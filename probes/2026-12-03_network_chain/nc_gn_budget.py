# -*- coding: utf-8 -*-
"""World M on the whole pool: what the held-out excess is made of -- variance and bias of the regularised estimate.

Label: probe, sandbox; my check (Fable).  Closed world, no real data.  Numbers not to be quoted.

The estimate is x = (A + P)^-1 J'W y with A = J'WJ (rows' information) and P the prior (bin averages + smoothness).
For a truth x_t and noise of the stated size, in the linearised chain:
    covariance of the estimate      H^-1 A H^-1                 (H = A + P)
    its bias                        b = -H^-1 P x_t             (the prior pulls the truth towards smooth)
    held-out chi2 of the estimate minus that of the truth, on an independent copy, on average
                                    tr[(A H^-1)^2]  +  b' A b   (variance term + bias term)
    effective number of parameters  tr[A H^-1]
In world M the truth is known (E = 0, O = the simulated map), so both terms can be computed and compared with what
repeated noise copies actually give.  This checks the whole chain of statements "the posterior is honest" and "the
held-out chi2 measures the estimate's error", and it says how much of the error at the chosen strength is bias.
The same two terms along the correlation length (A kept at the chosen solution) give the strength the TRUTH would
choose, to compare with the one the held-out rows chose.

Written before the run (2026-12-03; probability):
  B1 (0.6)  the mean excess over 12 noise copies is within 15 percent of variance term + bias term.
  B2 (0.5)  at the chosen ELL the bias term is less than half of the predicted excess.
  B3 (0.6)  the bias of the 96 bin averages of O (phi-mean removed) is below 0.5 posterior errors in rms.
  B4 (0.6)  the predicted excess along ELL is smallest within one grid step (a factor sqrt 2) of the ELL the held-out
            rows chose (0.125).
usage: python -B nc_gn_budget.py -> nc_gn_budget.json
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
os.environ.setdefault("NC_STAGE", "ka")
import nc_gn as GN  # noqa: E402

R, C, T, DEV, NG, F64, NEg, NPg = GN.R, GN.C, GN.T, GN.DEV, GN.NG, GN.F64, GN.NEg, GN.NPg
CACHE = R.CACHE if R.SMOKE else GN.CACHE_FULL
ELLS = tuple(0.5 / np.sqrt(2.0) ** k for k in range(9))
NCOPY = 3 if R.SMOKE else 12


def main():
    t0 = time.time()
    S = R.Setup(CACHE, 1)
    G = GN.Grid(S)
    ch = S.ch
    ell = 0.125 if R.SMOKE else float(json.load(open(os.path.join(HERE, "nc_gn_worldm_full.json"), encoding="utf-8"))["best_ell_gn"])
    w = S.weights(S.var_d)
    sig = np.sqrt(S.var_d + S.var_m)
    with torch.no_grad():
        y_true = ch.sums(ch.mass_truth())[1][S.tb]
    x_t = torch.cat([torch.zeros(NG, dtype=F64, device=DEV), ch.cmap.reshape(-1)])
    noise = lambda seed: torch.as_tensor(np.random.default_rng(seed).standard_normal(S.nrow) * sig, device=DEV)
    chi = lambda pred, y: float(torch.sum(G.white(y - pred, w) ** 2))
    with torch.no_grad():
        lin_gap = chi(G.rows(x_t), y_true)                        # the grid's lookup of the map against the kernel's own
    x0, c0, pr0, H, nit = G.solve(y_true + noise(20261250), w, ell)
    Hg = H.to(DEV)
    Pg = G.prior(ell)
    A = Hg - Pg
    del H
    out = {"label": "probe, sandbox; closed world", "ell": ell, "n_pairs": ch.n, "n_rows": S.nrow, "n_groups": S.G, "chi2_of_grid_truth_against_kernel_truth": lin_gap, "along_ell": {}}

    def terms(P):
        Hi = torch.linalg.inv(A + P)
        M = A @ Hi
        b = -(Hi @ (P @ x_t))
        return float(torch.trace(M)), float(torch.sum(M * M.T)), float(b @ (A @ b)), b, Hi
    peff, var_t, bias_t, b, Hi = terms(Pg)
    out.update({"p_eff": peff, "variance_term": var_t, "bias_term": bias_t, "predicted_excess": var_t + bias_t})
    print("ELL %g: effective number of parameters %.1f ; predicted held-out excess over the truth: variance %.1f + bias %.1f = %.1f   (%.0f s)"
          % (ell, peff, var_t, bias_t, var_t + bias_t, time.time() - t0), flush=True)
    # bias of the bin averages of O, in posterior errors
    post = Hi.cpu().numpy()
    Bm = np.zeros((96, NG))
    idx = np.arange(NG).reshape(NEg, NPg)
    for be in range(8):
        for bp in range(12):
            Bm[be * 12 + bp, idx[be * 6:(be + 1) * 6, bp * 8:(bp + 1) * 8].reshape(-1)] = 1.0 / 48.0
    Tbin = np.kron(np.eye(8), np.eye(12) - 1.0 / 12.0)
    sd_bin = np.sqrt(np.clip(np.diag(Tbin @ (Bm @ post[NG:, NG:] @ Bm.T) @ Tbin), 0, None))
    b_bin = Tbin @ (Bm @ b[NG:].cpu().numpy())
    t_bin = Tbin @ (Bm @ x_t[NG:].cpu().numpy())
    out["bias_bins_O"] = {"rms_in_posterior_errors": float(np.sqrt(np.mean((b_bin / sd_bin) ** 2))), "largest_in_posterior_errors": float(np.max(np.abs(b_bin / sd_bin))),
                          "rms": float(np.sqrt(np.mean(b_bin ** 2))), "rms_of_truth": float(np.sqrt(np.mean(t_bin ** 2)))}
    print("  bias of the 96 bin averages of O: rms %.2e (the truth's bin averages: %.2e) = %.2f posterior errors in rms, largest %.2f"
          % (out["bias_bins_O"]["rms"], out["bias_bins_O"]["rms_of_truth"], out["bias_bins_O"]["rms_in_posterior_errors"], out["bias_bins_O"]["largest_in_posterior_errors"]), flush=True)
    del Hi, post
    torch.cuda.empty_cache()
    # observed excess over noise copies
    ex = []
    with torch.no_grad():
        pred_t = y_true
    for k in range(NCOPY):
        yA, yB = y_true + noise(20261400 + k), y_true + noise(20261500 + k)
        xk, ck, prk, Hk, nk = G.solve(yA, w, ell, x0=x0)
        del Hk
        with torch.no_grad():
            ex.append(chi(G.rows(xk), yB) - chi(pred_t, yB))
        print("  copy %2d: held-out excess %.1f   (%.0f s)" % (k, ex[-1], time.time() - t0), flush=True)
    out["observed_excess"] = {"values": ex, "mean": float(np.mean(ex)), "sem": float(np.std(ex, ddof=1) / np.sqrt(len(ex)))}
    print("observed excess: %.1f +- %.1f (mean of %d copies) ; predicted %.1f" % (np.mean(ex), out["observed_excess"]["sem"], len(ex), var_t + bias_t), flush=True)
    # the two terms along ELL (A kept at this solution)
    del Pg
    torch.cuda.empty_cache()
    for e in ELLS:
        Pb, Ps = GN.CF.priors(e)
        P = torch.as_tensor(Pb + Ps, dtype=F64, device=DEV)
        pe, v, bi, _, Hi = terms(P)
        del P, Hi
        torch.cuda.empty_cache()
        out["along_ell"]["%.6g" % e] = {"p_eff": pe, "variance_term": v, "bias_term": bi, "predicted_excess": v + bi}
        print("  ELL %-8.4g effective parameters %.1f ; variance %.1f + bias %.1f = %.1f   (%.0f s)" % (e, pe, v, bi, v + bi, time.time() - t0), flush=True)
    best = float(min(out["along_ell"], key=lambda k: out["along_ell"][k]["predicted_excess"]))
    out["ell_of_smallest_predicted_excess"] = best
    pred = var_t + bias_t
    out["tests"] = {"B1": bool(abs(np.mean(ex) / pred - 1.0) < 0.15), "B2": bool(bias_t < 0.5 * pred),
                    "B3": bool(out["bias_bins_O"]["rms_in_posterior_errors"] < 0.5), "B4": bool(abs(np.log2(best / ell)) <= 0.5 + 1e-9)}
    print("the predicted excess is smallest at ELL %.4g (the held-out rows chose %g)" % (best, ell))
    print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "nc_gn_budget%s.json" % ("_smoke" if R.SMOKE else "")), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
