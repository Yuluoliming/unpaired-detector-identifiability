"""Where the group rows do not close: the residuals of gt_resid.npz split by the kind of group.  PROBE, CPU only.

A group = (coarse eta bin of the mu+, coarse eta bin of the mu-, phi-bin difference d = (phi bin of mu- minus phi
bin of mu+) mod 12).  For the J/psi almost all pairs have d = 0 (same phi bin), 1 (mu- one bin up) or 11 (one bin
down); d = 1 and d = 11 are the two charge orderings.

For each resonance, window and class of groups: number of rows, chi2 of the means and of the variances, the
weighted mean of the pulls, and the weighted mean of (data variance / model variance - 1).

Written before looking at the dump -- what I expect (probabilities):
  PR1 (0.6) J/psi, 2 s68: the excess of the variance rows over the number of rows sits in the groups with d = 1 or 11
      (more than 70% of it), not in d = 0.
  PR2 (0.6) J/psi, 2 s68: the two orderings have opposite signs in (data / model - 1) of the variance, each more than
      2 of its errors from zero -- what is left of the ordering effect after the direction term.
  PR3 (0.5) J/psi: in the frozen window no class of groups has chi2 per row above 1.5 for the variance rows.
  PR4 (0.6) Z, 2 s68: no class of groups (by the two muons' |eta| class: both < 1.2, mixed, both >= 1.2) has a
      weighted mean pull of the variance rows beyond 3 of its errors.

usage: python -B gt_resid_read.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NE, NP = 8, 12
WIN = ("frozen", "n1p5", "n2p0", "n2p5")


def classes(res, gkey):
    iep, ien, d = gkey // (NE * NP), (gkey // NP) % NE, gkey % NP
    inner = lambda i: (i >= 2) & (i <= 5)                                   # |eta| < 1.2
    reg = np.where(inner(iep) & inner(ien), 0, np.where(inner(iep) | inner(ien), 1, 2))
    out = {"all": np.ones(gkey.size, bool)}
    for k, name in enumerate(("both |eta| < 1.2", "one on each side of 1.2", "both |eta| >= 1.2")):
        out[name] = reg == k
    if res == "J":
        out["d = 0 (same phi bin)"] = d == 0
        out["d = 1 (mu- one bin up)"] = d == 1
        out["d = 11 (mu- one bin down)"] = d == 11
        out["d = 1 or 11"] = (d == 1) | (d == 11)
        out["other d"] = ~((d == 0) | (d == 1) | (d == 11))
        for k, name in enumerate(("both |eta| < 1.2", "one on each side of 1.2", "both |eta| >= 1.2")):
            for dd in (1, 11):
                out["%s, d = %d" % (name, dd)] = (reg == k) & (d == dd)
    else:
        out["same eta bin"] = iep == ien
        out["|d - 6| <= 1 (back to back in phi)"] = np.abs(d - 6) <= 1
        out["|d - 6| >= 2"] = np.abs(d - 6) >= 2
    return out


def main():
    z = np.load(os.path.join(HERE, "gt_resid.npz"))
    out = {"label": "probe; residuals of the group rows by kind of group", "tables": {}}
    for res in "ZJ":
        for w in WIN:
            p = "%s_%s_" % (res, w)
            if p + "gkey" not in z.files:
                continue
            ok = z[p + "ok"].astype(bool)
            cl = classes(res, z[p + "gkey"])
            tab = out["tables"]["%s %s" % (res, w)] = {}
            for name, sel in cl.items():
                s = sel & ok
                row = {"rows": int(s.sum())}
                for kk in ("mu", "v"):
                    d, m, wt = z[p + kk + "_data"][s], z[p + kk + "_model"][s], z[p + kk + "_w"][s]
                    pull = (d - m) * np.sqrt(wt)
                    row[kk] = {"chi2": float(np.sum(pull ** 2)), "mean_pull": float(pull.mean()) if pull.size else 0.0,
                               "mean_pull_in_errors": float(pull.sum() / np.sqrt(max(pull.size, 1)))}
                    if kk == "v" and pull.size:
                        wr = wt * m * m                                      # weights of the ratio data / model
                        row[kk]["ratio_minus_1"] = float(np.sum(wr * (d / m - 1.0)) / np.sum(wr))
                        row[kk]["ratio_error"] = float(1.0 / np.sqrt(np.sum(wr)))
                    if kk == "mu" and pull.size:
                        row[kk]["difference_MeV"] = float(1e3 * np.sum(wt * (d - m)) / np.sum(wt))
                        row[kk]["difference_error_MeV"] = float(1e3 / np.sqrt(np.sum(wt)))
                tab[name] = row
    T = out["tests"] = {}
    j = out["tables"].get("J n2p0")
    if j:
        ex = lambda name: j[name]["v"]["chi2"] - j[name]["rows"]
        T["PR1"] = {"excess_all": ex("all"), "excess_d_1_or_11": ex("d = 1 or 11"), "excess_d_0": ex("d = 0 (same phi bin)"),
                    "hit": bool(ex("all") > 0 and ex("d = 1 or 11") > 0.7 * ex("all"))}
        a, b = j["d = 1 (mu- one bin up)"]["v"], j["d = 11 (mu- one bin down)"]["v"]
        T["PR2"] = {"up": [a["ratio_minus_1"], a["ratio_error"]], "down": [b["ratio_minus_1"], b["ratio_error"]],
                    "hit": bool(a["ratio_minus_1"] * b["ratio_minus_1"] < 0 and abs(a["ratio_minus_1"]) > 2 * a["ratio_error"] and abs(b["ratio_minus_1"]) > 2 * b["ratio_error"])}
    jf = out["tables"].get("J frozen")
    if jf:
        worst = max((v["v"]["chi2"] / v["rows"], k) for k, v in jf.items() if v["rows"] >= 5)
        T["PR3"] = {"largest_chi2_per_row": worst[0], "class": worst[1], "hit": bool(worst[0] <= 1.5)}
    zt = out["tables"].get("Z n2p0")
    if zt:
        worst = max((abs(zt[k]["v"]["mean_pull_in_errors"]), k) for k in ("both |eta| < 1.2", "one on each side of 1.2", "both |eta| >= 1.2"))
        T["PR4"] = {"largest_mean_pull_in_errors": worst[0], "class": worst[1], "hit": bool(worst[0] <= 3.0)}
    json.dump(out, open(os.path.join(HERE, "gt_resid_read.json"), "w", encoding="utf-8"), indent=1)
    for key, tab in out["tables"].items():
        print("== %s" % key)
        for name, r in tab.items():
            if r["rows"] == 0:
                continue
            print("  %-36s rows %3d | means chi2 %7.1f, data - model %+7.3f +- %.3f MeV | variances chi2 %7.1f, data/model - 1 = %+.4f +- %.4f"
                  % (name, r["rows"], r["mu"]["chi2"], r["mu"].get("difference_MeV", 0.0), r["mu"].get("difference_error_MeV", 0.0), r["v"]["chi2"],
                     r["v"].get("ratio_minus_1", 0.0), r["v"].get("ratio_error", 0.0)))
    print("tests: " + json.dumps(T))


if __name__ == "__main__":
    main()
