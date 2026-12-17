# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): the J/psi spectrum with finer |y| bins in the endcap.

jpsi_weights_v2.py: the known answer through the kernel passes for the mean mass, but the standard deviation of
the two most forward cells is 0.45% and 0.67% too large.  My reading: the spectrum has one curve for 1.2 < |y| <
2.4, while its index changes with |y|; where the resolution changes fast with pT and eta this shows.
Here the last |y| bin is split: Y5 = [0, 0.6, 1.2, 1.6, 2.0, 2.4].  Everything else as v2 (cut at 8 and 13 GeV,
the two tables T1 and T2 found by turns).

Readings, per cell after the kernel (same draws for every set of weights), chain minus truth of the known answer,
in units of the DATA's statistical error of that cell:
    mean mass:  error = sd / sqrt(signal);        variance:  error = sqrt((fourth central moment - variance^2) / signal).
The line for both: 0.32 (added in quadrature it enlarges the error by 5%; the 5% is the choice).

Written before looking (2026-11-28, 06:14):
 Y0  spectrum_fit5 with the three old |y| bins gives the index of spectrum_fit3 to 1e-9 (the code is the same).
 Y1  with three |y| bins the variance of at least two cells is beyond the line (v2 saw it as a ratio of sd).
 Y2  with five |y| bins mean and variance of every cell are within the line.  Probability 0.5.
 Y3  data: index at 30 GeV of the three endcap bins differs by more than 0.2 between the first and the last.
     Probability 0.5.

FIRST RUN (06:21; *_first_run.*): Y0 and Y1 right, Y3 right (data: 5.55, 6.00, 6.43), Y2 wrong: the two forward cells
are cured (variance 1.74 and 1.87 errors -> -0.05 and +0.17) but the cells 7 and 8, which belong to 0.6 < |y| < 1.2,
stay at 0.54 and 0.66.  Same cause, one bin further in.  Added before the second run: Y7 = [0, 0.3, 0.6, 0.9, 1.2,
1.6, 2.0, 2.4].  Written before the second run (06:26):
 Y4  with seven |y| bins mean and variance of every cell are within the line.  Probability 0.5.

usage: python -B jpsi_weights_v3.py     (GPU)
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
import jpsi_weights_v2 as W2  # noqa: E402
import spectrum_fit5 as S5  # noqa: E402
import g3fit3_gpu as GG  # noqa: E402

F, H, T, P2, q = W1.F, W1.H, W1.T, W1.P2, W1.q
CELLS = W2.CELLS
Y3 = np.array([0.0, 0.6, 1.2, 2.4])
Y5 = np.array([0.0, 0.6, 1.2, 1.6, 2.0, 2.4])
Y7 = np.array([0.0, 0.3, 0.6, 0.9, 1.2, 1.6, 2.0, 2.4])
SETS = (("3y", Y3), ("5y", Y5), ("7y", Y7))
LINE = 0.32


def chain(D, M, b, Y):
    agg_all = S5.aggregate(M, b, Y)
    kc = (S5.E_LO[agg_all["ilo"]] >= 8.5 - 1e-9) & (S5.E_HI[agg_all["ihi"]] >= 13.5 - 1e-9)
    agg = {k: v[kc] for k, v in agg_all.items()}
    r = S5.fit(agg, S5.data_hists(D, (D["mu_lo"] >= 8.5) & (D["mu_hi"] >= 13.5), Y), 14.0, 20.0, Y)
    m8 = W1.above(M)
    w0 = np.zeros(M["mass"].size)
    w0[m8] = S5.row_weights(W1.sub(M, m8), b[m8], r)
    w, t1, t2, rounds, move, lost = W2.rake(D, M, w0, True)
    return r, w, t1, t2, rounds, move


def kernel_stats(M, keep, weights, seed):
    cat = lambda a, c: np.concatenate([M[a][keep], M[c][keep]])
    pool = {"n": int(keep.size), "q": cat("q1", "q2").astype(np.int8), "pt": cat("pt1", "pt2").astype(np.float32), "gpt": cat("pt1", "pt2").astype(np.float64),
            "eta": cat("eta1", "eta2").astype(np.float32), "phi": cat("phi1", "phi2").astype(np.float32)}
    P = GG.pool_to_device(pool)
    out = {}
    for name, w in weights.items():
        m = GG.make_model("J", P, np.arange(pool["n"]), seed, n_rep=1, weights=w[keep])
        s = W2.to_np(GG.model_sums(m, None)).reshape(len(CELLS), -1, 10).sum(axis=1)
        GG.free(m)
        with np.errstate(divide="ignore", invalid="ignore"):
            mu, m2, m3, m4 = (s[:, i] / s[:, 0] for i in (1, 2, 3, 4))
            var = m2 - mu * mu
            m4c = m4 - 4 * mu * m3 + 6 * mu * mu * m2 - 3 * mu ** 4
        out[name] = {"mean": mu, "var": var, "m4c": m4c, "weight": s[:, 0]}
    return out


def main():
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(W1.DATA, "hi_*.bin")))
    M, B = W1.load(files[:100], "model_hi_000_100"), W1.load(files[100:130], "pseudo_hi_100_130")
    b, bB = (M["pt_pre"] / 30.0) ** 4, (B["pt_pre"] / 30.0) ** 4
    D = P2.load_data()
    d8 = W1.above(D)
    res = {}

    print("=== the data ===")
    sets, fits = {}, {}
    for name, Y in SETS:
        r, w, t1, t2, rounds, move = chain(D, M, b, Y)
        fits[name], sets["data_" + name] = (r, t1, t2), w
        i30 = r["par"][:, 1]
        res["data_" + name] = {"index_at_30": [q(x) for x in i30], "index_at_50": [q(x) for x in i30 + r["par"][:, 2] * np.log(50.0 / 30.0)],
                               "chi2": q(r["chi2"], 6), "ndf": r["bins"] - r["parameters"], "rounds": rounds, "last_move": move}
        print(" %s: chi2 %.0f / %d ; index at 30: %s ; at 50: %s ; tables: %d rounds, last move %.1e" % (
            name, r["chi2"], r["bins"] - r["parameters"], " ".join("%.2f" % x for x in i30),
            " ".join("%.2f" % x for x in i30 + r["par"][:, 2] * np.log(50.0 / 30.0)), rounds, move))
    agg_all = H.aggregate(M, b)
    kc = (H.E_LO[agg_all["ilo"]] >= 8.5 - 1e-9) & (H.E_HI[agg_all["ihi"]] >= 13.5 - 1e-9)
    old = H.fit({k: v[kc] for k, v in agg_all.items()}, H.data_hists(D, (D["mu_lo"] >= 8.5) & (D["mu_hi"] >= 13.5)), 14.0, 20.0, delta=0.0)
    res["Y0_largest_difference_to_spectrum_fit3"] = float(np.max(np.abs(old["par"] - fits["3y"][0]["par"])))
    print(" Y0: largest difference of the nine spectrum numbers to spectrum_fit3: %.1e" % res["Y0_largest_difference_to_spectrum_fit3"])

    print("=== known answer (spectrum, trigger with the 17 GeV step, efficiency falling with the opening angle) ===")
    g = lambda d: np.clip(1.075 - 0.5 * d["dphi"], 0.85, 1.10)
    wb = bB * np.exp(F.lns_true(B["pt_pre"], B["absy_pre"])) * T.trigger_paths(B["mu_lo"], B["mu_hi"]) * g(B)
    winB = (B["mass"] >= 2.95) & (B["mass"] < 3.25)
    Dk = W1.sub(B, winB)
    Dk["w"] = wb[winB] * (D["w"][d8].sum() / wb[winB & W1.above(B)].sum())
    for name, Y in SETS:
        r, w, _, _, rounds, move = chain(Dk, M, b, Y)
        sets["ka_" + name] = w
        i30 = r["par"][:, 1]
        print(" %s: chi2 %.0f / %d ; index at 30: %s" % (name, r["chi2"], r["bins"] - r["parameters"], " ".join("%.2f" % x for x in i30)))
        res["ka_" + name] = {"index_at_30": [q(x) for x in i30], "chi2": q(r["chi2"], 6), "ndf": r["bins"] - r["parameters"]}
    m8 = W1.above(M)
    sets["ka_truth"] = np.where(m8, b * np.exp(F.lns_true(M["pt_pre"], M["absy_pre"])) * T.trigger_paths(M["mu_lo"], M["mu_hi"]) * g(M), 0.0)
    print("    truth index at 30 at |y| = 0.3, 0.9, 1.4, 1.8, 2.2: " + " ".join("%.2f" % F.index_true(30.0, y) for y in (0.3, 0.9, 1.4, 1.8, 2.2)))

    keep = np.flatnonzero(m8)[:W2.N_USE]
    GG.setup()
    ks = kernel_stats(M, keep, sets, [74210901])
    with open(os.path.join(HERE, "jpsi_weights.json"), encoding="utf-8") as f:
        sig = {int(k): v["data_signal"] for k, v in json.load(f)["check_1"]["cells"].items()}
    res["cells"], worst = {}, {n: 0.0 for n, _ in SETS}
    print(" cell | known answer, chain minus truth, in the data's errors: 3, 5, 7 |y| bins (mean, variance each) | data, 7 minus 5 |y| bins: mean (MeV), variance (relative)")
    for i, c in enumerate(CELLS):
        if not (ks["ka_truth"]["weight"][i] > 0 and sig[c] > 100):
            continue
        ref = ks["data_7y"]
        e_mean = np.sqrt(ref["var"][i] / sig[c])
        e_var = np.sqrt((ref["m4c"][i] - ref["var"][i] ** 2) / sig[c])
        row = {"data_error_of_the_mean_MeV": float(1000 * e_mean), "data_relative_error_of_the_variance": float(e_var / ref["var"][i])}
        for name, _ in SETS:
            dm = (ks["ka_" + name]["mean"][i] - ks["ka_truth"]["mean"][i]) / e_mean
            dv = (ks["ka_" + name]["var"][i] - ks["ka_truth"]["var"][i]) / e_var
            row["ka_" + name] = {"mean_in_errors": float(dm), "variance_in_errors": float(dv)}
            worst[name] = max(worst[name], abs(dm), abs(dv))
        row["data_7y_minus_5y_mean_MeV"] = float(1000 * (ks["data_7y"]["mean"][i] - ks["data_5y"]["mean"][i]))
        row["data_7y_over_5y_variance_minus_1"] = float(ks["data_7y"]["var"][i] / ks["data_5y"]["var"][i] - 1.0)
        res["cells"][str(c)] = row
        print(" %4d | " % c + " ; ".join("%+.2f %+.2f" % (row["ka_" + n]["mean_in_errors"], row["ka_" + n]["variance_in_errors"]) for n, _ in SETS)
              + " | %+.4f  %+.5f   (data's errors: mean %.3f MeV, variance %.4f)" % (
                  row["data_7y_minus_5y_mean_MeV"], row["data_7y_over_5y_variance_minus_1"], row["data_error_of_the_mean_MeV"], row["data_relative_error_of_the_variance"]))
    res["worst_in_errors"] = worst
    res["line"] = LINE
    res["pass"] = {k: bool(v <= LINE) for k, v in worst.items()}
    print(" largest of all: " + ", ".join("%s %.2f" % (n, worst[n]) for n, _ in SETS) + " ; line %.2f" % LINE)
    r, t1, t2 = fits["7y"]
    np.savez(os.path.join(HERE, "jpsi_weight_recipe_v3.npz"), par=r["par"], e1=r["e1"], e2=r["e2"], y_edges=Y7, x_low=H.XL, T1=t1, T2=t2,
             T1_edges_mu_lo=np.asarray(F.S3[0][1], dtype=np.float64), T1_edges_mu_hi=np.asarray(F.S3[1][1], dtype=np.float64),
             T1_edges_absy=np.asarray(F.S3[2][1], dtype=np.float64), T2_edges_dphi=W2.E_D, T2_edges_abs_eta_hi=W2.E_H, base_power=4.0, base_pt=30.0,
             steps=np.array([8.0, 13.0]), check_weights_first_rows=sets["data_7y"][:200000])
    res["seconds"] = q(time.time() - t0, 3)
    with open(os.path.join(HERE, "jpsi_weights_v3.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
