# -*- coding: utf-8 -*-
"""Diagnostic 10: agreement between the anchor model (primary) and the fallback model."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
V = os.path.join(ROOT, "verify", "T4")


def load(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def main():
    d = load(os.path.join(V, "E1_fit_data.json"))
    m = load(os.path.join(V, "E1_fit_mc_z.json"))
    for lab, obj in (("data", d), ("mc", m)):
        refs = obj["reference"]
        for res in (["z"] if lab == "mc" else ["jpsi", "ups1s", "z"]):
            ref = refs[res]
            print("%s %-5s ref anchor mu=%.5f+-%.5f | alt mu=%.5f+-%.5f  (alt chi2/ndf=%.2f)" % (
                lab, res, ref["mu"], ref["mu_err"], ref["alt"]["mu"],
                ref["alt"]["mu_err"], ref["alt"].get("chi2_ndf", float("nan"))))
            bl = obj["bins"][res] if isinstance(obj["bins"], dict) else obj["bins"]
            rows = [b for b in bl if "dmm" in b and b.get("alt", {}).get("dmm") is not None]
            a = np.array([b["dmm"] for b in rows])
            c = np.array([b["alt"]["dmm"] for b in rows])
            sig = np.array([max(b["dmm_err"], 1e-12) for b in rows])
            print("   bins=%d  median|a-c|=%.2e  max|a-c|=%.2e  corr=%.4f  "
                  "median |a-c|/err=%.2f  rms a=%.3e c=%.3e" % (
                      len(rows), np.median(np.abs(a - c)), np.max(np.abs(a - c)),
                      float(np.corrcoef(a, c)[0, 1]),
                      np.median(np.abs(a - c) / sig), np.sqrt(np.mean(a ** 2)),
                      np.sqrt(np.mean(c ** 2))))
            print("   alt chi2/ndf median %.2f max %.2f  primary chi2 n/a" % (
                np.median([b["alt"].get("chi2_ndf", np.nan) for b in rows]),
                np.max([b["alt"].get("chi2_ndf", np.nan) for b in rows])))
    # what fraction of bins have alt sigma wildly different from the reference sigma
    for lab, obj in (("data", d), ("mc", m)):
        for res in (["z"] if lab == "mc" else ["jpsi", "ups1s", "z"]):
            ref = obj["reference"][res]
            bl = obj["bins"][res] if isinstance(obj["bins"], dict) else obj["bins"]
            s = np.array([b["sigma"] for b in bl if "sigma" in b])
            sa = np.array([b["alt"]["sigma"] for b in bl if b.get("alt", {}).get("sigma")])
            print("%s %-5s sigma: anchor %.4f..%.4f (med %.4f) | alt %.4f..%.4f (med %.4f) | ref %.4f" % (
                lab, res, s.min(), s.max(), np.median(s), sa.min(), sa.max(),
                np.median(sa), ref["sigma"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
