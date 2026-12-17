#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""HOREV1 self-checks of SPEC section 8, part B (checks 7, 8, 9)."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "1"

import json
import math
import sys

import numpy as np

import horev1_impl as H

OUT = {}


def rel(a, b):
    d = abs(a - b)
    s = max(abs(a), abs(b))
    return d / s if s > 0 else d


def check7(res):
    pairs = [("A3", "N", "B1", "N"), ("A4", "N", "B2", "N")]
    out = {}
    ok = True
    worst = 0.0
    for c1, v1, c2, v2 in pairs:
        r1 = res["configurations"][c1]
        r2 = res["configurations"][c2]
        cells = [str(z) for z in r1["cells"]]
        mx = 0.0
        detail = {}
        for ce in cells:
            a = r1["variants"][v1]["cells"][ce]
            b = r2["variants"][v2]["cells"][ce]
            for k in ("delta1e4", "s", "chi2", "fixed_chi2"):
                if a[k] is None or b[k] is None:
                    detail.setdefault("null", []).append((c1, v1, ce, k))
                    continue
                mx = max(mx, rel(a[k], b[k]))
        worst = max(worst, mx)
        okk = mx <= 1e-12 and "null" not in detail
        ok = ok and okk
        out["%s/%s vs %s/%s" % (c1, v1, c2, v2)] = dict(
            pass_=bool(okk), max_rel_diff=mx, detail=detail)
    OUT["check7"] = dict(pass_=bool(ok), max_rel_diff=worst, pairs=out)
    print("check7", ok, worst, flush=True)


def check8(res):
    out = {}
    ok = True
    worst = 0.0
    for cid, reg, okey, skey, weighted, ref, variants, _n in H.CONFIGS:
        if not weighted:
            continue
        r = H.REGIONS[reg]
        de, fe, cg, x = H.region_grid(reg)
        mx = 0.0
        nzero = 0
        nskip = 0
        for cell in r["cells"]:
            os3 = np.asarray(H.DATA[okey[0]][okey[1]][cell], float)
            ss3 = np.asarray(H.DATA[skey[0]][skey[1]][cell], float)
            fw, diag = H.upsilon_weights(reg, cell, ref, os3, ss3, cg)
            # the reported weights must be the ones used for every variant
            rp = np.asarray(res["configurations"][cid]["pt_weights"][str(cell)][
                r["lines"][0]], float)
            # compare all lines
            for l in range(len(r["lines"])):
                rl = np.asarray(
                    res["configurations"][cid]["pt_weights"][str(cell)][
                        r["lines"][l]], float)
                mx = max(mx, float(np.abs(rl - fw[l]).max()
                                   / max(1e-300, np.abs(fw[l]).max())))
            for li in range(len(r["lines"])):
                dg = diag[li] if diag is not None else None
                if dg is None:
                    nskip += 1
                    continue
                sig, mod = dg["sig"], dg["mod"]
                pos = mod > 0
                nzero += int(np.sum(~pos))
                if not np.any(pos):
                    continue
                lhs = fw[li][pos] * mod[pos]
                rhs = (sig[pos] / sig.sum()) * mod.sum()
                mx = max(mx, float(np.abs(lhs - rhs).max()
                                   / max(1e-300, np.abs(rhs).max())))
                if np.any(fw[li][~pos] != 0.0):
                    mx = max(mx, 1.0)
        okk = mx <= 1e-12
        ok = ok and okk
        worst = max(worst, mx)
        out[cid] = dict(pass_=bool(okk), max_rel=float(mx),
                        zero_mod_bins=nzero, skipped_lines=nskip)
    OUT["check8"] = dict(pass_=bool(ok), max_rel=worst, configs=out)
    print("check8", ok, worst, flush=True)


def check9(res):
    z = np.load(os.path.join(H.BASE, "horev1_curves.npz"))
    bad = []
    worst = 0.0
    for cid, c in res["configurations"].items():
        reg = c["region"]
        nb = H.REGIONS[reg]["nb"]
        L = len(c["lines"])
        for v in c["variants_order"]:
            vv = c["variants"][v]
            if vv["sum_fixed_ndf"] != len(c["cells"]) * (nb - (L + 2)):
                bad.append((cid, v, "sum_fixed_ndf"))
            for ce in [str(q) for q in c["cells"]]:
                cd = vv["cells"][ce]
                if cd["fixed_ndf"] != nb - (L + 2):
                    bad.append((cid, v, ce, "fixed_ndf"))
                if cd["closure_ndf"] != cd["fixed_ndf"] - 2:
                    bad.append((cid, v, ce, "closure_ndf"))
                oskey = "%s|os|%s" % (cid, ce)
                if oskey not in z.files:
                    bad.append((cid, ce, "os curve missing"))
                    continue
                diff = abs(float(z[oskey].sum()) - cd["n_data"])
                worst = max(worst, diff / max(1.0, abs(cd["n_data"])))
                if diff > 1e-8 * max(1.0, abs(cd["n_data"])):
                    bad.append((cid, ce, "n_data", diff))
    OUT["check9"] = dict(pass_=not bad, worst_rel=worst, bad=bad[:10])
    print("check9", not bad, flush=True)


def main():
    H.load_all()
    with open(os.path.join(H.BASE, "horev1_results.json"), "r",
              encoding="utf-8") as fh:
        res = json.load(fh)
    check7(res)
    check8(res)
    check9(res)
    with open(os.path.join(H.BASE, "selfcheck_B.json"), "w",
              encoding="utf-8") as fh:
        json.dump(H.sanitize(OUT), fh, indent=1)
    print("wrote selfcheck_B.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
