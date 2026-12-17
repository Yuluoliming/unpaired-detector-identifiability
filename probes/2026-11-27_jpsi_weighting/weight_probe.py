# -*- coding: utf-8 -*-
"""Probe for the design of the weighting of the new J/psi sample to the kinematics of the data.
Not a formal run: sandbox numbers, not to be quoted.

Question: if the generator-level sample (studies/JPG1M-r, 26 parts) is weighted to the data's distribution in
three quantities of the pair (transverse momentum, |rapidity|, cosine of the helicity angle of the positive muon),
(1) how many effective pairs remain and how large are the weights, (2) how much of the data sits where the sample
has no rows, (3) do quantities that were not used for the weights (the transverse momenta of the two muons, their
mean, the occupancy of the twelve cells, the opening in azimuth) then agree with the data.

What this probe does NOT do: the sample is taken at generator level (no detector response; mass window on the
generated dimuon mass), the background under the peak is removed with the straight line through the sidebands
(factor 0.75), not the parabola.  It is a proxy for choosing the design, nothing more.

Data: dimuon_pairs_v1 (read only), selection as in data_kinematics.py (both muons pT > 3.5, |eta| < 2.4, exactly
two muons, the twelve cells).  The data are split in two halves by the parity of the row index: the weights come
from half A, the comparison is made with half B.

Written before looking (2026-11-27):
 E1  medium binning: effective pairs in the twelve cells between 1.5 and 2.3 million (pT x |y| alone gave about
     2.4 million with 25 parts).
 E2  share of the data signal in bins without sample rows: below 0.5 % at every binning.
 E3  transverse momentum of the softer muon: does not close at the coarse binning (some bin with more than 1 % of
     the data off by more than 5 %), closes within 3 % at the fine binning.  Occupancy of the twelve cells: within
     2 % at the medium binning.
 E4  largest weight over the mean weight (rows in the twelve cells): below 30 at the medium binning.
 E5  half A against half B of the data on the same quantities: chi2 per bin near 1 (between 0.5 and 2).

usage: python -B weight_probe.py
"""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-24_jpsi_sample"))
import data_kinematics as DK  # noqa: E402  (kin, the grid, the paths; its self test is run below)

MAN = os.path.join(ROOT, "studies", "JPG1M-r", "S3_manifest.json")
ONIA = DK.ONIA
INF = 1.0e9
BINNINGS = {
    "coarse": {"pt": [0, 8, 12, 16, 20, 23, 26, 30, 35, 40, 50, 70, INF], "absy": [0, 0.6, 1.2, 1.8, 2.4, 10], "cos": np.linspace(-1, 1, 11).tolist()},
    "medium": {"pt": [0, 8, 10, 12, 14, 16, 18, 20, 21, 22, 23, 24, 26, 28, 30, 33, 36, 40, 45, 50, 60, 80, INF],
               "absy": [0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 10], "cos": np.linspace(-1, 1, 21).tolist()},
    "fine": {"pt": [0, 8, 10, 12, 14, 16, 18, 19, 20, 20.5, 21, 21.5, 22, 22.5, 23, 24, 25, 26, 27, 28, 30, 32, 34, 36, 38, 40, 45, 50, 60, 80, INF],
             "absy": [0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 10], "cos": np.linspace(-1, 1, 41).tolist()},
}
CHECK = {"mu_lo": [3.5, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20, 30, INF], "mu_hi": [3.5, 8, 10, 12, 13, 14, 16, 18, 20, 24, 30, 40, INF],
         "pbar": [5, 8, 10, 11, 12, 13, 14, 15, 17, 20, 25, 40], "dphi": np.linspace(0, 0.6, 13).tolist() + [3.2],
         "cell": (np.arange(21) - 0.5).tolist(), "abs_eta_hi": [0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4]}


def derived(v):
    a = DK.grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])
    ptp, y, cc, _ = DK.kin(v["pt1"], v["eta1"], v["phi1"], v["q1"], v["pt2"], v["eta2"], v["phi2"], v["q2"])
    hard = v["pt1"] >= v["pt2"]
    return {"cell": np.asarray(a["cell"], dtype=np.int64), "pt": ptp, "absy": np.abs(y), "cos": cc,
            "mu_lo": np.minimum(v["pt1"], v["pt2"]), "mu_hi": np.maximum(v["pt1"], v["pt2"]), "pbar": np.asarray(a["pbar_t"], dtype=np.float64),
            "dphi": np.abs(np.angle(np.exp(1j * (v["phi1"] - v["phi2"])))), "abs_eta_hi": np.abs(np.where(hard, v["eta1"], v["eta2"]))}


def load_data():
    out = {}
    i = lambda a: int(round((a - DK.JLO) / DK.JW))
    for p in sorted(glob.glob(os.path.join(DK.PAIRS, "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            bj = np.floor((m - DK.JLO) / DK.JW).astype(np.int64)
            w = np.where((bj >= i(2.95)) & (bj < i(3.25)), 1.0, 0.0)
            w = np.where(((bj >= i(2.70)) & (bj < i(2.90))) | ((bj >= i(3.30)) & (bj < i(3.50))), -0.75, w)
            pre = (w != 0.0) & (np.asarray(d["nMuon"]) == 2)
            v = {k: np.asarray(d[k][pre], dtype=np.float64) for k in ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")}
            w = w[pre]
        half = (np.flatnonzero(pre) % 2).astype(np.int64)
        dv = derived(v)
        ok = np.isin(dv["cell"], ONIA)
        dv = {k: x[ok] for k, x in dv.items()}
        dv["w"], dv["half"] = w[ok], half[ok]
        for k, x in dv.items():
            out.setdefault(k, []).append(x)
    return {k: np.concatenate(x) for k, x in out.items()}


def load_sample():
    man = json.load(open(MAN, encoding="utf-8"))
    out, n_rows = {}, 0
    for part in man["parts"]:
        with np.load(part["path"]) as z:
            v = {k: np.asarray(z[k], dtype=np.float64) for k in ("m", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "weight")}
        n_rows += v["m"].size
        ok = (v["pt1"] > 3.5) & (v["pt2"] > 3.5) & (np.abs(v["eta1"]) < 2.4) & (np.abs(v["eta2"]) < 2.4) & (v["m"] >= 2.95) & (v["m"] < 3.25)
        v = {k: x[ok] for k, x in v.items()}
        dv = derived(v)
        ok = np.isin(dv["cell"], ONIA)
        dv = {k: x[ok] for k, x in dv.items()}
        dv["g"] = v["weight"][ok]
        for k, x in dv.items():
            out.setdefault(k, []).append(x)
    return {k: np.concatenate(x) for k, x in out.items()}, n_rows


def index3(d, b):
    e = [np.asarray(b[k], dtype=np.float64) for k in ("pt", "absy", "cos")]
    n = [len(x) - 1 for x in e]
    i = [np.clip(np.searchsorted(e[j], d[k], side="right") - 1, 0, n[j] - 1) for j, k in enumerate(("pt", "absy", "cos"))]
    return (i[0] * n[1] + i[1]) * n[2] + i[2], n[0] * n[1] * n[2]


def hist(x, edges, w):
    return np.histogram(x, bins=np.asarray(edges, dtype=np.float64), weights=w)[0]


def q(v, d=4):
    return float("{:.{}g}".format(float(v), d))


def main():
    st = DK.self_test()
    print("self test of the decay angle:", st)
    if not st["pass"]:
        raise SystemExit("self test failed")
    D = load_data()
    S, n_rows = load_sample()
    A, B = D["half"] == 0, D["half"] == 1
    res = {"self_test": st, "data_signal": {"all": q(D["w"].sum(), 9), "half_A": q(D["w"][A].sum(), 9), "half_B": q(D["w"][B].sum(), 9)},
           "data_rows_used": int(D["w"].size), "sample_rows_all": int(n_rows), "sample_rows_selected": int(S["g"].size),
           "sample_effective_pairs_before_weighting": q(S["g"].sum() ** 2 / np.sum(S["g"] ** 2), 7)}
    # known answer of the weighting itself: weight the sample to itself with other generator weights -> the weighted
    # histogram of the three quantities equals the target bin by bin
    rng = np.random.default_rng(73750001)
    fake = S["g"] * np.exp(0.5 * rng.standard_normal(S["g"].size))
    idx, nb = index3(S, BINNINGS["medium"])
    tgt, mod = np.bincount(idx, weights=fake, minlength=nb), np.bincount(idx, weights=S["g"], minlength=nb)
    W = np.divide(tgt, mod, out=np.zeros(nb), where=mod > 0)
    back = np.bincount(idx, weights=S["g"] * W[idx], minlength=nb)
    res["known_answer_weighting_reproduces_its_target"] = q(np.max(np.abs(back - tgt)) / tgt.max(), 3)
    print("known answer: weighted sample against its target, largest difference over the largest bin:", res["known_answer_weighting_reproduces_its_target"])
    # noise floor: half A against half B of the data on the check quantities
    res["data_half_A_against_half_B"] = {}
    for k, e in CHECK.items():
        a, b = hist(D[k][A], e, D["w"][A]), hist(D[k][B], e, D["w"][B])
        va, vb = hist(D[k][A], e, D["w"][A] ** 2), hist(D[k][B], e, D["w"][B] ** 2)
        use = (va + vb) > 0
        res["data_half_A_against_half_B"][k] = {"chi2_per_bin": q(np.sum((a - b)[use] ** 2 / (va + vb)[use]) / use.sum(), 3), "bins": int(use.sum())}
    res["binnings"] = {}
    for name, b in BINNINGS.items():
        idx_d, nb = index3(D, b)
        idx_s, _ = index3(S, b)
        tgt = np.bincount(idx_d[A], weights=D["w"][A], minlength=nb)
        var_t = np.bincount(idx_d[A], weights=D["w"][A] ** 2, minlength=nb)
        mod = np.bincount(idx_s, weights=S["g"], minlength=nb)
        rows = np.bincount(idx_s, minlength=nb)
        Wb = np.divide(np.clip(tgt, 0, None), mod, out=np.zeros(nb), where=mod > 0)
        w = S["g"] * Wb[idx_s]
        tot = np.clip(tgt, 0, None).sum()
        row = {"bins": int(nb), "bins_with_data_signal": int(np.sum(tgt > 0)), "bins_with_negative_signal_estimate": int(np.sum(tgt < 0)),
               "share_of_data_in_bins_without_sample_rows": q(np.clip(tgt, 0, None)[rows == 0].sum() / tot, 3),
               "share_of_data_in_bins_with_fewer_than_25_rows": q(np.clip(tgt, 0, None)[rows < 25].sum() / tot, 3),
               "share_of_data_in_bins_where_the_data_error_exceeds_10_percent": q(np.clip(tgt, 0, None)[(tgt > 0) & (np.sqrt(var_t) > 0.1 * tgt)].sum() / tot, 3),
               "effective_pairs": q(w.sum() ** 2 / np.sum(w ** 2), 7),
               "largest_weight_over_mean": q(w.max() / w[w > 0].mean(), 4), "share_of_rows_with_zero_weight": q(np.mean(w == 0), 3),
               "weight_percentiles_over_mean_50_90_99_99p9": [q(x / w[w > 0].mean(), 3) for x in np.percentile(w[w > 0], [50, 90, 99, 99.9])]}
        per = {}
        for c in ONIA:
            s = S["cell"] == c
            ws = w[s]
            per[str(c)] = {"data_signal_both_halves": q(D["w"][D["cell"] == c].sum(), 7), "effective_pairs": q(ws.sum() ** 2 / max(np.sum(ws ** 2), 1e-300), 6),
                           "rows": int(s.sum())}
            per[str(c)]["effective_over_data"] = q(per[str(c)]["effective_pairs"] / max(per[str(c)]["data_signal_both_halves"], 1.0), 3)
        row["per_cell"] = per
        scale = D["w"][B].sum() / w.sum()
        clo = {}
        for k, e in CHECK.items():
            d, vd = hist(D[k][B], e, D["w"][B]), hist(D[k][B], e, D["w"][B] ** 2)
            m, vm = scale * hist(S[k], e, w), scale ** 2 * hist(S[k], e, w ** 2)
            big = d > 0.01 * d.sum()
            rel = (m - d)[big] / d[big]
            use = (vd + vm) > 0
            clo[k] = {"chi2_per_bin": q(np.sum((m - d)[use] ** 2 / (vd + vm)[use]) / use.sum(), 4), "bins": int(use.sum()),
                      "largest_relative_difference_in_bins_with_over_1_percent_of_the_data": q(np.max(np.abs(rel)), 3),
                      "model_over_data_in_those_bins": [q(1 + x, 4) for x in rel]}
        row["closure_on_quantities_not_used"] = clo
        # the three quantities themselves, half B (they are used: this shows the noise of the weights only)
        own = {}
        for j, k in enumerate(("pt", "absy", "cos")):
            d, vd = hist(D[k][B], b[k], D["w"][B]), hist(D[k][B], b[k], D["w"][B] ** 2)
            m, vm = scale * hist(S[k], b[k], w), scale ** 2 * hist(S[k], b[k], w ** 2)
            use = (vd + vm) > 0
            own[k] = q(np.sum((m - d)[use] ** 2 / (vd + vm)[use]) / use.sum(), 3)
        row["chi2_per_bin_on_the_three_quantities_half_B"] = own
        res["binnings"][name] = row
        print("\n== binning", name, "==")
        print(json.dumps({k: v for k, v in row.items() if k not in ("per_cell", "closure_on_quantities_not_used")}, ensure_ascii=False))
        print(" per cell (data signal, effective pairs, ratio):", "; ".join("%s: %.0f, %.0f, %.2f" % (c, x["data_signal_both_halves"], x["effective_pairs"], x["effective_over_data"]) for c, x in per.items()))
        for k, x in clo.items():
            print("  closure %-10s chi2/bin %-8s largest rel. diff %-7s model/data %s" % (k, x["chi2_per_bin"], x["largest_relative_difference_in_bins_with_over_1_percent_of_the_data"], x["model_over_data_in_those_bins"]))
    print("\nhalf A against half B:", json.dumps(res["data_half_A_against_half_B"]))
    print(json.dumps({k: v for k, v in res.items() if k not in ("binnings", "data_half_A_against_half_B")}, ensure_ascii=False))
    with open(os.path.join(HERE, "weight_probe.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
