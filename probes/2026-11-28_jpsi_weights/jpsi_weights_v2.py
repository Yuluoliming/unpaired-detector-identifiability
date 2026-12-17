# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): the J/psi weights with the opening angle in them.
Ziqing, 2026-11-28: cut at 8 and 13 GeV (as jpsi_weights.py already does); put the opening angle into the weight.

    w = b x S x T1[softer muon pT, harder muon pT, |y|] x T2[opening angle in phi, |eta| of the harder muon]
b and S as in jpsi_weights.py (the spectrum fit is not changed).  T1 and T2 are found together: T1 is set so that
the model has the data's signal counts in its bins, then T2 in its bins, and so on in turn until neither moves by
more than 1e-4 (iterative proportional fitting).  jpsi_weights.py applied T2 once on top of T1, which left the
muon pT margins open.

Known answer, through the kernel (the path the fit will take): pseudo-data from 30 other files with a known
spectrum, the trigger with the 17 GeV step, and an efficiency that falls with the opening angle,
g = clip(1.075 - 0.5 dphi, 0.85, 1.10) (the size of what the data show).  The whole chain is run on the pseudo-
data.  The model sample is then passed through the kernel three times with the same draws: with the chain's
weights, with the chain's weights without T2, and with the true weights (known spectrum x trigger x g, row by
row).  Reading: mean mass and standard deviation per cell, chain minus truth, in units of the data's statistical
error of that cell's mean (sd / sqrt(signal)).

The line: 0.32 of the data's statistical error per cell.  Added in quadrature it enlarges that error by 5%
(sqrt(1 + 0.32^2) = 1.05); the 5% is the choice, the 0.32 follows.

Written before looking (2026-11-28, 06:05):
 V1  T1 and T2 settle within 40 rounds; afterwards the closure chi2 of the opening angle AND of the two muon pT
     is below 2 per bin on the data.  Probability 0.7.
 V2  known answer, with T2: every cell within 0.32 of the data's error.  Probability 0.6.
 V3  known answer, without T2: at least two cells beyond 0.32.  Probability 0.5.
 V4  data: mean mass with T2 minus without, after the kernel, between -0.10 and 0 MeV in every cell (the one-step
     variant gave -0.004 to -0.073).  Probability 0.7.

usage: python -B jpsi_weights_v2.py     (GPU)
"""
import glob
import json
import os
import sys
import time

import numpy as np

os.environ.setdefault("G3FIT3_GPU_RNG", "torch")
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "task_book", "G3_payload"))
import jpsi_weights as W1  # noqa: E402
import g3fit3_gpu as GG  # noqa: E402

F, H, T, P2, q = W1.F, W1.H, W1.T, W1.P2, W1.q
CELLS = (1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18)
E_D, E_H = np.asarray(P2.CHECK["dphi"], dtype=np.float64), np.asarray(P2.CHECK["abs_eta_hi"], dtype=np.float64)
NB2 = (len(E_D) - 1) * (len(E_H) - 1)
N_USE = 8000000
M_NOM = 3.0969


def idx2(d):
    return (np.clip(np.searchsorted(E_D, d["dphi"], side="right") - 1, 0, len(E_D) - 2) * (len(E_H) - 1)
            + np.clip(np.searchsorted(E_H, d["abs_eta_hi"], side="right") - 1, 0, len(E_H) - 2))


def rake(D, M, w0, with_t2=True, rounds=40, window=(2.95, 3.25)):
    """T1, T2 by turns.  D: data rows with signed weights (signal = window - sidebands); M: model rows; w0: the
    model's weights before the tables (zero below the steps).  Returns final weights, T1, T2, rounds, last move."""
    d8, m8 = W1.above(D), (w0 > 0) & (M["mass"] >= window[0]) & (M["mass"] < window[1])
    i1d, nb1 = P2.index_nd(W1.sub(D, d8), F.S3)
    i1m, _ = P2.index_nd(M, F.S3)
    i2d, i2m = idx2(W1.sub(D, d8)), idx2(M)
    tg1 = np.clip(np.bincount(i1d, weights=D["w"][d8], minlength=nb1), 0, None)
    tg2 = np.bincount(i2d, weights=D["w"][d8], minlength=NB2)
    t1, t2, move, k = np.ones(nb1), np.ones(NB2), np.inf, 0
    for k in range(1, rounds + 1):
        mw = np.bincount(i1m[m8], weights=(w0 * t2[i2m])[m8], minlength=nb1)
        n1 = np.divide(tg1, mw, out=np.zeros(nb1), where=mw > 0)
        if not with_t2:
            t1, move = n1, 0.0
            break
        mw2 = np.bincount(i2m[m8], weights=(w0 * n1[i1m])[m8], minlength=NB2)
        ok = (tg2 >= 100.0) & (mw2 > 0)
        n2 = np.where(ok, tg2 / np.where(ok, mw2, 1.0), 1.0)
        n2 = n2 / (n2[ok] * tg2[ok]).sum() * tg2[ok].sum()
        both = (n1 > 0) & (t1 > 0)
        move = max(np.max(np.abs(np.log(n1[both] / t1[both]))) if both.any() else 0.0, np.max(np.abs(np.log(n2 / t2))))
        t1, t2 = n1, n2
        if move < 1e-4:
            break
    lost = float(tg1[np.bincount(i1m[m8], weights=w0[m8], minlength=nb1) == 0].sum() / tg1.sum())
    return w0 * t1[i1m] * t2[i2m], t1, t2, k, float(move), lost


def chain2(D, M, b, agg, with_t2=True):
    r = H.fit(agg, H.data_hists(D, (D["mu_lo"] >= 8.5) & (D["mu_hi"] >= 13.5)), 14.0, 20.0, delta=0.0)
    m8 = W1.above(M)
    w0 = np.zeros(M["mass"].size)
    w0[m8] = H.row_weights(W1.sub(M, m8), b[m8], r)
    return (r,) + rake(D, M, w0, with_t2)


def to_np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def kernel_cells(M, keep, weights, seed):
    """Per cell after the kernel (theta = 0), same draws for every weight set: mean mass (GeV), sd (GeV), weight."""
    cat = lambda a, c: np.concatenate([M[a][keep], M[c][keep]])
    pool = {"n": int(keep.size), "q": cat("q1", "q2").astype(np.int8), "pt": cat("pt1", "pt2").astype(np.float32), "gpt": cat("pt1", "pt2").astype(np.float64),
            "eta": cat("eta1", "eta2").astype(np.float32), "phi": cat("phi1", "phi2").astype(np.float32)}
    P = GG.pool_to_device(pool)
    out = {}
    for name, w in weights.items():
        m = GG.make_model("J", P, np.arange(pool["n"]), seed, n_rep=1, weights=w[keep])
        s = to_np(GG.model_sums(m, None)).reshape(len(CELLS), -1, 10).sum(axis=1)
        GG.free(m)
        with np.errstate(divide="ignore", invalid="ignore"):
            mu = s[:, 1] / s[:, 0]
            out[name] = {"mean": M_NOM + mu, "sd": np.sqrt(s[:, 2] / s[:, 0] - mu * mu), "weight": s[:, 0]}
    return out


def main():
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(W1.DATA, "hi_*.bin")))
    M, B = W1.load(files[:100], "model_hi_000_100"), W1.load(files[100:130], "pseudo_hi_100_130")
    b, bB = (M["pt_pre"] / 30.0) ** 4, (B["pt_pre"] / 30.0) ** 4
    D = P2.load_data()
    d8 = W1.above(D)
    agg_all = H.aggregate(M, b)
    kc = (H.E_LO[agg_all["ilo"]] >= 8.5 - 1e-9) & (H.E_HI[agg_all["ihi"]] >= 13.5 - 1e-9)
    agg = {k: v[kc] for k, v in agg_all.items()}
    res = {}
    var = ("cos", "pt", "dphi", "pbar", "abs_eta_hi", "mu_lo", "mu_hi")

    print("=== the data ===")
    r, w2, t1, t2, rounds, move, lost = chain2(D, M, b, agg, True)
    _, w1, _, _, _, _, _ = chain2(D, M, b, agg, False)
    c2, c1 = W1.closure(D, M, w2, var), W1.closure(D, M, w1, var)
    res["data"] = {"rounds": rounds, "last_move": move, "T2_min_max": [q(t2.min()), q(t2.max())], "share_of_data_without_model": lost,
                   "closure_with_T2": c2, "closure_without_T2": c1,
                   "effective_share_with_T2": q(float(w2[w2 > 0].sum() ** 2 / (w2[w2 > 0] ** 2).sum() / (w2 > 0).sum()))}
    print(" T1 and T2 settled in %d rounds (last move %.1e) ; T2 between %.3f and %.3f ; effective share %.3f" % (rounds, move, t2.min(), t2.max(), res["data"]["effective_share_with_T2"]))
    for name, c in (("without T2", c1), ("with T2", c2)):
        print("   closure %-11s chi2 / bins: " % name + "  ".join("%s %.0f/%d" % (k, v["chi2"], v["bins"]) for k, v in c.items()))

    print("=== known answer: pseudo-data with an efficiency that falls with the opening angle ===")
    g = lambda d: np.clip(1.075 - 0.5 * d["dphi"], 0.85, 1.10)
    wb = bB * np.exp(F.lns_true(B["pt_pre"], B["absy_pre"])) * T.trigger_paths(B["mu_lo"], B["mu_hi"]) * g(B)
    winB = (B["mass"] >= 2.95) & (B["mass"] < 3.25)
    Dk = W1.sub(B, winB)
    Dk["w"] = wb[winB] * (D["w"][d8].sum() / wb[winB & W1.above(B)].sum())
    rk, wk2, _, tk2, rk_rounds, rk_move, _ = chain2(Dk, M, b, agg, True)
    _, wk1, _, _, _, _, _ = chain2(Dk, M, b, agg, False)
    m8 = W1.above(M)
    w_true = np.where(m8, b * np.exp(F.lns_true(M["pt_pre"], M["absy_pre"])) * T.trigger_paths(M["mu_lo"], M["mu_hi"]) * g(M), 0.0)
    print(" chain on the pseudo-data: %d rounds (last move %.1e) ; T2 between %.3f and %.3f" % (rk_rounds, rk_move, tk2.min(), tk2.max()))

    keep = np.flatnonzero(m8)[:N_USE]
    GG.setup()
    kc_ = kernel_cells(M, keep, {"data_with_T2": w2, "data_without_T2": w1, "ka_with_T2": wk2, "ka_without_T2": wk1, "ka_truth": w_true}, [74200901])
    with open(os.path.join(HERE, "jpsi_weights.json"), encoding="utf-8") as f:
        sig = {int(k): v["data_signal"] for k, v in json.load(f)["check_1"]["cells"].items()}
    res["cells"] = {}
    print(" cell | data's error of the mean (MeV) | known answer, chain minus truth, in that error: with T2 (mean, sd as mean-equivalent) ; without T2 | data: with T2 minus without (MeV) ; sd ratio")
    for i, c in enumerate(CELLS):
        if not (kc_["data_with_T2"]["weight"][i] > 0 and sig[c] > 100):
            continue
        e = 1000 * kc_["data_with_T2"]["sd"][i] / np.sqrt(sig[c])
        dm = lambda a, b_: 1000 * (kc_[a]["mean"][i] - kc_[b_]["mean"][i])
        row = {"data_error_of_the_mean_MeV": float(e),
               "ka_with_T2_mean_in_errors": float(dm("ka_with_T2", "ka_truth") / e), "ka_without_T2_mean_in_errors": float(dm("ka_without_T2", "ka_truth") / e),
               "ka_with_T2_sd_ratio": float(kc_["ka_with_T2"]["sd"][i] / kc_["ka_truth"]["sd"][i]), "ka_without_T2_sd_ratio": float(kc_["ka_without_T2"]["sd"][i] / kc_["ka_truth"]["sd"][i]),
               "data_with_minus_without_T2_MeV": float(dm("data_with_T2", "data_without_T2")), "data_sd_ratio_with_over_without": float(kc_["data_with_T2"]["sd"][i] / kc_["data_without_T2"]["sd"][i])}
        res["cells"][str(c)] = row
        print(" %4d | %.3f | %+.3f (sd ratio %.4f) ; %+.3f (sd ratio %.4f) | %+.4f ; %.4f" % (
            c, e, row["ka_with_T2_mean_in_errors"], row["ka_with_T2_sd_ratio"], row["ka_without_T2_mean_in_errors"], row["ka_without_T2_sd_ratio"],
            row["data_with_minus_without_T2_MeV"], row["data_sd_ratio_with_over_without"]))
    np.savez(os.path.join(HERE, "jpsi_weight_recipe_v2.npz"), par=r["par"], e1=r["e1"], e2=r["e2"], y_edges=F.Y3, x_low=H.XL, T1=t1, T2=t2,
             T1_edges_mu_lo=np.asarray(F.S3[0][1], dtype=np.float64), T1_edges_mu_hi=np.asarray(F.S3[1][1], dtype=np.float64),
             T1_edges_absy=np.asarray(F.S3[2][1], dtype=np.float64), T2_edges_dphi=E_D, T2_edges_abs_eta_hi=E_H, base_power=4.0, base_pt=30.0,
             steps=np.array([8.0, 13.0]), check_weights_first_rows=w2[:200000])
    res["seconds"] = q(time.time() - t0, 3)
    with open(os.path.join(HERE, "jpsi_weights_v2.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
