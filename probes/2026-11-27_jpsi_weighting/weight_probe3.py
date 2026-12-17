# -*- coding: utf-8 -*-
"""Third step of the probe for the weighting of the new J/psi sample (sandbox numbers, not to be quoted).

The second step found that weights in (pair pT, |y|, cos theta) leave the softer muon wrong by a factor of up to 4
just below 8 GeV, where the data have a step.  This step (a) reads the shape of the steps from the data, (b) tries
the two ways out with the three decided quantities kept:
   C1  a cut on both muons placed above the steps, the same for data and sample, then S1;
   C2  no cut, S1 with finer bins in cos theta (80 bins);
and, for comparison, S3 (pT of the two muons and |y|) with and without the cut.

Written before looking (2026-11-27):
 G1  the step of the softer muon is at 8 GeV and is sharp: the data signal per 0.25 GeV rises by more than a factor
     3 between [7.5, 7.75) and [8.0, 8.25).
 G2  C1 with the cut softer > 8.5, harder > 13: closure on both muons within 5 %, at a loss of less than 15 % of
     the data signal.
 G3  C2 (finer cos theta, no cut): softer muon still off by more than 30 % somewhere.

usage: python -B weight_probe3.py
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import weight_probe as P1  # noqa: E402
import weight_probe2 as P2  # noqa: E402

q = P2.q
MED = P1.BINNINGS["medium"]
S1 = [("pt", MED["pt"]), ("absy", MED["absy"]), ("cos", MED["cos"])]
S1F = [("pt", MED["pt"]), ("absy", MED["absy"]), ("cos", np.linspace(-1, 1, 81).tolist())]
S3 = P2.SCHEMES["S3_mulo_muhi_absy"]
CUTS = {"none": (3.5, 3.5), "lo8p5_hi13": (8.5, 13.0), "lo9_hi14": (9.0, 14.0)}


def run(D, S, scheme, cut):
    kd = (D["mu_lo"] > cut[0]) & (D["mu_hi"] > cut[1])
    ks = (S["mu_lo"] > cut[0]) & (S["mu_hi"] > cut[1])
    Dc = {k: x[kd] for k, x in D.items()}
    Sc = {k: x[ks] for k, x in S.items()}
    A, B = Dc["half"] == 0, Dc["half"] == 1
    idx_d, nb = P2.index_nd(Dc, scheme)
    idx_s, _ = P2.index_nd(Sc, scheme)
    tgt = np.clip(np.bincount(idx_d[A], weights=Dc["w"][A], minlength=nb), 0, None)
    rows = np.bincount(idx_s, minlength=nb).astype(np.float64)
    w = np.divide(tgt, rows, out=np.zeros(nb), where=rows > 0)[idx_s]
    row = {"share_of_the_data_signal_kept": q(Dc["w"].sum() / D["w"].sum(), 4), "sample_rows_kept": int(ks.sum()), "bins": int(nb),
           "share_of_data_in_bins_without_sample_rows": q(tgt[rows == 0].sum() / tgt.sum(), 3),
           "effective_pairs": q(w.sum() ** 2 / np.sum(w ** 2), 7), "effective_pairs_over_data_signal": q(w.sum() ** 2 / np.sum(w ** 2) / Dc["w"].sum(), 3),
           "largest_weight_over_mean": q(w.max() / w[w > 0].mean(), 4)}
    per = {}
    for c in P1.ONIA:
        ws = w[Sc["cell"] == c]
        per[str(c)] = q(ws.sum() ** 2 / max(np.sum(ws ** 2), 1e-300) / max(Dc["w"][Dc["cell"] == c].sum(), 1.0), 3)
    row["effective_pairs_over_data_signal_per_cell"] = per
    scale = Dc["w"][B].sum() / w.sum()
    clo = {}
    for k, e in P2.CHECK.items():
        d, vd = P1.hist(Dc[k][B], e, Dc["w"][B]), P1.hist(Dc[k][B], e, Dc["w"][B] ** 2)
        m, vm = scale * P1.hist(Sc[k], e, w), scale ** 2 * P1.hist(Sc[k], e, w ** 2)
        big = d > 0.01 * d.sum()
        use = (vd + vm) > 0
        clo[k] = [q(np.sum((m - d)[use] ** 2 / (vd + vm)[use]) / use.sum(), 3), q(np.max(np.abs((m - d)[big] / d[big])), 3)]
    row["closure_chi2_per_bin_and_largest_relative_difference"] = clo
    return row


def main():
    D, S = P2.load_data(), P2.load_sample()
    res = {"steps_in_the_data_signal": {}}
    for k, e in (("mu_lo", np.arange(6.0, 11.01, 0.25)), ("mu_hi", np.arange(9.0, 17.01, 0.5)), ("pt", np.arange(16.0, 26.01, 0.5))):
        h = P1.hist(D[k], e, D["w"])
        hs = P1.hist(S[k], e, np.ones(S[k].size))
        res["steps_in_the_data_signal"][k] = {"edges": [q(x, 4) for x in e], "data_signal": [q(x, 5) for x in h], "sample_rows": [int(x) for x in hs]}
        print("data signal per bin of", k, "from", e[0], "step", e[1] - e[0], ":", " ".join("%.0f" % x for x in h))
    res["share_of_data_signal_with_softer_muon_below_8"] = q(D["w"][D["mu_lo"] < 8].sum() / D["w"].sum(), 4)
    res["share_of_data_signal_with_harder_muon_below_12"] = q(D["w"][D["mu_hi"] < 12].sum() / D["w"].sum(), 4)
    res["runs"] = {}
    for name, scheme, cut in (("S1_no_cut", S1, "none"), ("S1_fine_cos_no_cut", S1F, "none"), ("S1_cut_lo8p5_hi13", S1, "lo8p5_hi13"),
                              ("S1_cut_lo9_hi14", S1, "lo9_hi14"), ("S3_no_cut", S3, "none"), ("S3_cut_lo8p5_hi13", S3, "lo8p5_hi13")):
        r = run(D, S, scheme, CUTS[cut])
        res["runs"][name] = r
        print("\n==", name, "==")
        print(json.dumps({k: v for k, v in r.items() if k != "closure_chi2_per_bin_and_largest_relative_difference"}, ensure_ascii=False))
        print("  closure (chi2/bin, largest rel. diff):", "; ".join("%s %s %s" % (k, v[0], v[1]) for k, v in r["closure_chi2_per_bin_and_largest_relative_difference"].items()))
    print("\nshares:", res["share_of_data_signal_with_softer_muon_below_8"], res["share_of_data_signal_with_harder_muon_below_12"])
    with open(os.path.join(HERE, "weight_probe3.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
