# -*- coding: utf-8 -*-
"""K1b: the layer's own model with an independent template draw, the same quantities K1 recorded.

K1 (bg_fitlayer.toys) draws the data from the SAME template realization the fit then holds fixed, while the layer's
weight adds k^2 S as if the template were an independent draw. Those two are different models, so K1's numbers are
for the first one. Here the template is an independent Poisson draw of the same background, the data follow the true
background, and the fit sees the noisy template: the model the weight term was written for.

Lines: the same as K1's, written before this run (2026-11-29 02:5x PST): chi2/ndf of the toys' fits in 0.90 to 1.10,
the pull widths of N_m and B in 1 +- 0.05 (1200 toys), reported for k0, k1 and N_c.
"""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bg_fitlayer as F
import k7

T = 1200
SEED = 20261130


def main():
    a = np.load(F.OUTN); d = json.load(open(F.OUTJ))
    rng = np.random.default_rng(SEED)
    out = {}
    for res, cells in k7.CELLS.items():
        for cell in cells:
            if d[res][str(cell)]["fit"]["B"] <= 0:
                out["%s_%d" % (res, cell)] = {"skipped": "B <= 0"}
                continue
            rec = {k: a["%s_%d_%s" % (res, cell, k)] for k in k7.KEYS}
            N_m0 = max(float(rec["dw"].sum()) * 0.9, 1.0)
            ref = F.fit(rec, N_m0, iters=30)
            truth = ref["u"]
            xc, sc, xw, sw, fw = rec["xc"], rec["sc"], rec["xw"], rec["sw"], rec["fw"]
            kv = np.concatenate([truth[2] + truth[3] * xc, truth[2] + truth[3] * xw])
            S = rng.poisson(np.broadcast_to(np.concatenate([sc, sw]), (T, xc.size + xw.size))).astype(float)
            mu_c = np.broadcast_to(truth[1] * rec["fc"][None, :] + kv[None, :xc.size] * sc[None, :], (T, xc.size))
            mu_w = np.broadcast_to(truth[0] * float(fw.sum()) + (kv[None, xc.size:] * sw[None, :]).sum(1), (T,))
            Y = np.concatenate([rng.poisson(np.clip(mu_c, 0, None)),
                                rng.poisson(np.clip(mu_w, 0, None))[:, None]], axis=1)
            U = np.zeros((T, 4)); B = np.zeros(T); CH = np.zeros(T); sB = np.zeros(T); sBt = np.zeros(T)
            for t in range(T):
                rec_t = dict(rec)
                rec_t["sc"] = S[t, :xc.size]; rec_t["sw"] = S[t, xc.size:]
                rec_t["dc"] = Y[t, :xc.size]
                rec_t["dw"] = np.full(xw.size, Y[t, xc.size] / float(xw.size))
                f2 = F.fit(rec_t, N_m0, iters=30)
                U[t] = f2["u"]; B[t] = f2["B"]; CH[t] = f2["chi2"] / f2["ndf"]; sB[t] = f2["sB"]
                # the export's sB: conditional k covariance plus the template's count noise at the fitted k
                jb = np.array([rec_t["sw"].sum(), float(rec_t["xw"] @ rec_t["sw"])])
                vt = float(np.clip(f2["u"][2] + f2["u"][3] * rec_t["xw"], 0, None) ** 2 @ rec_t["sw"])
                sBt[t] = float(np.sqrt(float(jb @ f2["Ck_cond"] @ jb) + vt))
            out["%s_%d" % (res, cell)] = {
                "T": T, "u": truth.tolist(), "B": float(ref["B"]), "sB": float(ref["sB"]),
                "chi2_over_ndf": float(ref["chi2"] / ref["ndf"]),
                "toys_chi2_over_ndf_median": float(np.median(CH)),
                "pull_sd": {nm: float(((U[:, i] - truth[i]) / np.sqrt(np.diag(ref["Cov"]))[i]).std())
                            for i, nm in enumerate(("N_m", "N_c", "k0", "k1"))},
                "pull_mean": {nm: float(((U[:, i] - truth[i]) / np.sqrt(np.diag(ref["Cov"]))[i]).mean())
                              for i, nm in enumerate(("N_m", "N_c", "k0", "k1"))},
                "B_pull_sd": float(((B - ref["B"]) / ref["sB"]).std()),
                "B_pull_mean": float(((B - ref["B"]) / ref["sB"]).mean()),
                "B_pull_sd_two_source": float(((B - ref["B"]) / sBt).std()),
                "B_pull_mean_two_source": float(((B - ref["B"]) / sBt).mean())}
    json.dump(out, open(os.path.join(HERE, "bg_like_K1b.json"), "w"), indent=1)
    cells = [k for k, v in out.items() if "T" in v]
    bad_chi = [(k, round(out[k]["toys_chi2_over_ndf_median"], 3)) for k in cells
               if not (0.90 <= out[k]["toys_chi2_over_ndf_median"] <= 1.10)]
    bad_nm = [(k, round(out[k]["pull_sd"]["N_m"], 3)) for k in cells
              if not (0.95 <= out[k]["pull_sd"]["N_m"] <= 1.05)]
    bad_b = [(k, round(out[k]["B_pull_sd"], 3)) for k in cells if not (0.95 <= out[k]["B_pull_sd"] <= 1.05)]
    print("K1b: the layer's model with an independent template, %d toys per cell" % T)
    print("  chi2/ndf median: %d of %d outside 0.90-1.10 %s" % (len(bad_chi), len(cells), bad_chi))
    print("  N_m pull width:  %d of %d outside 1+-0.05 %s" % (len(bad_nm), len(cells), bad_nm))
    print("  B pull width:    %d of %d outside 1+-0.05 %s" % (len(bad_b), len(cells), bad_b))
    for k in cells:
        v = out[k]
        print("%-6s chi2/ndf %.2f -> toys %.2f | N_m %.3f (%+.3f) | B %.3f (%+.3f) | N_c %.3f | k0 %.3f" % (
            k, v["chi2_over_ndf"], v["toys_chi2_over_ndf_median"], v["pull_sd"]["N_m"], v["pull_mean"]["N_m"],
            v["B_pull_sd"], v["B_pull_mean"], v["pull_sd"]["N_c"], v["pull_sd"]["k0"]))


if __name__ == "__main__":
    main()
