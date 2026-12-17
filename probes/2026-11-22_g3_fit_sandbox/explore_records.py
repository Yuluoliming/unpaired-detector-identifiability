# -*- coding: utf-8 -*-
"""Exploration only: what the FSH2 records hold (no kernel, no draws)."""
import json
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
s3 = json.load(open(ROOT + r"\studies\FSH2\S3_fisher.json", encoding="utf-8"))
print("S3 keys", list(s3.keys()))
print("data_counts", {k: [round(v, 1) for v in vals] for k, vals in s3["data_counts"].items()})
print("prior", s3["prior"], "noise_factor", s3["noise_factor"], "frozen", s3["frozen"])
for r in s3["scenarios"]:
    if r["sets"] == "ZJ" and r["binning"] == "split" and r["charge_statistic"] and r["sigma_q"] == 0.0:
        print("names", r["names"])
        for k in ("prior", "post_err", "rho_par", "rho_par_c1", "rho_par_raw"):
            print(k, ["%.4g" % v for v in r[k]])
        print("n_negative", r["n_negative"])
for res in ("Z", "J"):
    b = json.load(open(ROOT + r"\studies\FSH2\S2_%s.json" % res, encoding="utf-8"))
    print(res, "keys", [k for k in b.keys()])
    print(res, "n_pairs", b["n_pairs"], "n_rep", b["n_rep"], "wall_s", b["wall_s"], "n_eff", b["n_eff_pairs"],
          "bad", b["n_bad_kernel"], b["n_invalid_max"])
    wc = np.array(b["weight_cell_range"], dtype=float)
    print(res, "weight_cell_range", np.round(wc, 1))
    for binning in ("merged", "split"):
        sub = b["bins"][binning]
        wb = np.array(sub["weight_bin"], dtype=float)
        st = np.array(sub["stats"], dtype=float)
        per = wb.size // len(b["cells"])
        key = "Z" if res == "Z" else "J_N2"
        nc = np.array(s3["data_counts"][key])
        nb = np.concatenate([nc[c] * wb[c * per:(c + 1) * per] / wc[c] for c in range(len(b["cells"]))])
        print(res, binning, "bins", wb.size, "data>=100:", int((nb >= 100).sum()), "model(world)>=100:", int((wb >= 100).sum()),
              "model>=30:", int((wb >= 30).sum()), "model>0:", int((wb > 0).sum()))
        sel = nb >= 100
        print("   weight_bin among data-used bins: min %.2f, 5%% %.2f, median %.1f, max %.1f" % (
            wb[sel].min(), np.percentile(wb[sel], 5), np.median(wb[sel]), wb[sel].max()))
        print("   data pairs in used bins %.0f of %.0f ; share of model weight in bins with model>=100: %.4f" % (
            nb[sel].sum(), nb.sum(), wb[wb >= 100].sum() / wb.sum()))
        print("   stats sample (first used bin)", st[np.flatnonzero(sel)[0]])
        if res == "Z" and binning == "split":
            for c in range(len(b["cells"])):
                print("   cell", b["cells"][c], "model pairs per class (sum over phi):",
                      np.round(wb[c * per:(c + 1) * per].reshape(12, 4).sum(axis=0), 0), "data n", nc[c])
