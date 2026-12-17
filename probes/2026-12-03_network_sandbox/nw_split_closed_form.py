# -*- coding: utf-8 -*-
"""The held-out share, with enough repetitions to count: the closed form in place of the network (probe; CPU; world M).

nw_split.py trained the network three times per share (0.5, 0.7, 0.8): nine choices, too few to say how often a
share picks which strength.  nw_closed_form.py showed that in this sandbox the network's answer is the closed-form
solution of the stated loss and priors (held-out chi2 3,764.8 against 3,763.4 at ELL 0.25), so the question can be
asked of the closed form, where a repetition costs a back-substitution:
    x = (f A'WA + P(ELL))^-1 f A'W y_train ,   score = (1 - f) |y_heldout - A x|^2 .
Schemes compared, 100 repetitions each (noise seeds 20261300 + repetition), ELL on a grid of factors of sqrt(2):
  single 5:5, single 7:3, single 8:2      one split, as in nw_split.py
  rotated 8:2                             the data in five parts, each part held out once, the five scores summed
For every repetition the final estimate is the full-data solution at the chosen ELL; it is read against the truth
(fine-grid correlation of O), next to the ELL the truth itself would pick.
Split emulation as in nw_split.py: a share f of the pairs gives rows with noise variance sigma^2 / f.

Written before the run (2026-12-03; probability):
  SC1 (0.6)  rotated 8:2 lands within one grid step (a factor sqrt 2) of the truth's pick in at least 80 of 100.
  SC2 (0.6)  for all four schemes the mean loss in fine-grid correlation (truth's pick minus chosen) is below 0.005.
  SC3 (0.6)  the spread of the chosen ELL (standard deviation of log2 ELL) is smaller for rotated 8:2 than for
             single 8:2.
  SC4 (0.5)  single 5:5 chooses, on average, a larger ELL (smoother) than single 8:2: with half the pairs to train
             on, the best strength for the training set is stronger than for the full set.
usage: python -B nw_split_closed_form.py -> nw_split_closed_form.json
"""
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nw_closed_form as CF  # noqa: E402

M, NE, NP, NG = CF.M, CF.NE, CF.NP, CF.NG
ELLS = tuple(0.5 / np.sqrt(2.0) ** k for k in range(7))          # 0.5 ... 0.0625
NREP, SEED0 = 100, 20261300


def main():
    t0 = time.time()
    R = M.Rows()
    cmap = np.load(os.path.join(CF.ROOT, r"D:\otus_program_data\otus_fastsim\artifacts", "b0s_contwidth_v1.npz"))["cmap"].astype(float)
    A = CF.design(R)
    Aw, _ = R.white(A, R.y)
    sw = np.sqrt(R.w)
    dm = lambda Y: np.stack([M.demean(Y[:, k], R.w, R.g, R.G) * sw for k in range(Y.shape[1])], axis=1)
    y_m, sig = R.cols["lam"], np.sqrt(R.e2)
    AtA = Aw.T @ Aw
    cm = cmap - cmap.mean(axis=1, keepdims=True)
    cnorm = np.sqrt(np.sum(cm * cm))

    def corr_cols(X):
        """fine-grid correlation of O with the truth, per column of X (2 NG, k)."""
        O = X[NG:].reshape(NE, NP, -1)
        O = O - O.mean(axis=1, keepdims=True)
        return np.einsum("epk,ep->k", O, cm) / (np.sqrt(np.sum(O * O, axis=(0, 1))) * cnorm)

    # noise: five parts per repetition for the rotation; separate train / held-out draws for 5:5 and 7:3
    parts = np.stack([np.random.default_rng(SEED0 + r).standard_normal((5, R.n)) for r in range(NREP)])       # (rep, 5, n), unit variance
    extra = np.stack([np.random.default_rng(SEED0 + 5000 + r).standard_normal((4, R.n)) for r in range(NREP)])
    part_noise = parts * np.sqrt(5.0) * sig[None, None, :]                                # each part: a fifth of the pairs
    full_rot = y_m[None, :] + part_noise.mean(axis=1)                                      # the full data of the rotation
    singles = {}
    for j, f in ((0, 0.5), (2, 0.7)):
        tr = y_m[None, :] + extra[:, j] * sig[None, :] / np.sqrt(f)
        ho = y_m[None, :] + extra[:, j + 1] * sig[None, :] / np.sqrt(1.0 - f)
        singles[f] = (tr, ho, f * tr + (1.0 - f) * ho)
    out = {"label": "probe, sandbox; closed world", "ells": list(ELLS), "n_rep": NREP, "schemes": {}}
    score = {k: np.zeros((len(ELLS), NREP)) for k in ("single_5_5", "single_7_3", "single_8_2", "rotated_8_2")}
    corr_full = {k: np.zeros((len(ELLS), NREP)) for k in ("rot", 0.5, 0.7)}
    for ie, ell in enumerate(ELLS):
        Pb, Ps = CF.priors(ell)
        P = Pb + Ps
        # full data (three sets of noise: the rotation's, the 5:5 split's, the 7:3 split's)
        Hf = AtA + P
        for key, Y in (("rot", full_rot), (0.5, singles[0.5][2]), (0.7, singles[0.7][2])):
            X = np.linalg.solve(Hf, Aw.T @ dm(Y.T))
            corr_full[key][ie] = corr_cols(X)
        # single 5:5 and 7:3
        for f, name in ((0.5, "single_5_5"), (0.7, "single_7_3")):
            tr, ho, _ = singles[f]
            X = np.linalg.solve(f * AtA + P, f * (Aw.T @ dm(tr.T)))
            score[name][ie] = (1.0 - f) * np.sum((dm(ho.T) - Aw @ X) ** 2, axis=0)
        # 8:2, five rotations; the first rotation is the single 8:2 split
        H8 = 0.8 * AtA + P
        for k in range(5):
            others = [j for j in range(5) if j != k]
            tr = y_m[None, :] + part_noise[:, others].mean(axis=1)
            ho = y_m[None, :] + part_noise[:, k]
            X = np.linalg.solve(H8, 0.8 * (Aw.T @ dm(tr.T)))
            s = 0.2 * np.sum((dm(ho.T) - Aw @ X) ** 2, axis=0)
            score["rotated_8_2"][ie] += s
            if k == 0:
                score["single_8_2"][ie] = s
        print("ELL %.4f done: full-data fine-grid correlation %.4f (mean over %d repetitions)   (%.0f s)" % (ell, corr_full["rot"][ie].mean(), NREP, time.time() - t0), flush=True)
    lg = np.log2(np.array(ELLS))
    for name, key in (("single_5_5", 0.5), ("single_7_3", 0.7), ("single_8_2", "rot"), ("rotated_8_2", "rot")):
        ch = np.argmin(score[name], axis=0)
        tr = np.argmax(corr_full[key], axis=0)
        got = corr_full[key][ch, np.arange(NREP)]
        best = corr_full[key][tr, np.arange(NREP)]
        # how decisive: score at the chosen ELL against its two neighbours, median over repetitions
        out["schemes"][name] = {"counts_per_ell": [int((ch == i).sum()) for i in range(len(ELLS))],
                                "truth_pick_counts_per_ell": [int((tr == i).sum()) for i in range(len(ELLS))],
                                "within_one_step_of_truth": int((np.abs(ch - tr) <= 1).sum()),
                                "mean_log2_ell": float(lg[ch].mean()), "sd_log2_ell": float(lg[ch].std(ddof=1)),
                                "mean_corr": float(got.mean()), "mean_loss_vs_truth_pick": float((best - got).mean()), "largest_loss": float((best - got).max())}
        r = out["schemes"][name]
        print("%-12s chosen ELL counts %s | truth's pick %s | within one step %d/%d | sd of log2 ELL %.2f | fine-grid correlation %.4f, loss against the truth's pick: mean %.4f, largest %.4f"
              % (name, r["counts_per_ell"], r["truth_pick_counts_per_ell"], r["within_one_step_of_truth"], NREP, r["sd_log2_ell"], r["mean_corr"], r["mean_loss_vs_truth_pick"], r["largest_loss"]))
    out["mean_corr_at_fixed_ell_full_data"] = [float(v) for v in corr_full["rot"].mean(axis=1)]
    print("fixed ELL, full data: mean fine-grid correlation per ELL " + " ".join("%.4f" % v for v in out["mean_corr_at_fixed_ell_full_data"]))
    s = out["schemes"]
    out["tests"] = {"SC1": bool(s["rotated_8_2"]["within_one_step_of_truth"] >= 80),
                    "SC2": bool(all(v["mean_loss_vs_truth_pick"] < 0.005 for v in s.values())),
                    "SC3": bool(s["rotated_8_2"]["sd_log2_ell"] < s["single_8_2"]["sd_log2_ell"]),
                    "SC4": bool(s["single_5_5"]["mean_log2_ell"] > s["single_8_2"]["mean_log2_ell"])}
    print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "nw_split_closed_form.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
