# -*- coding: utf-8 -*-
"""Comparison of an implementer's histograms with the reference (probe; CPU).  Applies no pass line.

usage: compare.py --ref <reference folder> --out <implementer's output folder>
For every line found in the reference folder and each variant N, Nnp, B and each of the two sums (index 0: sum w, index 1: sum w^2):
largest absolute difference, largest relative difference (per bin |d| / max(|ref|, |out|), 0 where both are 0), the same relative to the
largest reference bin, the number of bins differing by more than 1e-9 relative, and the totals.
"""
import argparse
import json
import os
import sys

import numpy as np

VARS = ("N", "Nnp", "B")
THR = 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", default="", help="where to write the summary json (default: nowhere; the implementer's folder is never written to)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    lines = sorted(f[:-4] for f in os.listdir(a.ref) if f.endswith(".npz"))
    summary = {}
    for line in lines:
        fo = os.path.join(a.out, line + ".npz")
        print("== %s" % line)
        if not os.path.exists(fo):
            print("   no output file", fo)
            continue
        zr, zo = np.load(os.path.join(a.ref, line + ".npz")), np.load(fo)
        for v in VARS:
            if v not in zo.files:
                print("   %-4s missing in the output" % v)
                continue
            r, o = np.asarray(zr[v], dtype=np.float64), np.asarray(zo[v], dtype=np.float64)
            if r.shape != o.shape:
                print("   %-4s shape differs: reference %s output %s" % (v, r.shape, o.shape))
                continue
            for k, nm in ((0, "sum w  "), (1, "sum w^2")):
                d = np.abs(o[k] - r[k])
                den = np.maximum(np.abs(r[k]), np.abs(o[k]))
                rel = np.divide(d, den, out=np.zeros_like(d), where=den > 0)
                big = max(float(np.abs(r[k]).max()), 1e-300)
                nb = int((rel > THR).sum())
                print("   %-4s %s  max|diff| %.3e  max rel %.3e  max|diff|/largest bin %.3e  bins with rel > 1e-9: %d  total ref %.12g out %.12g (diff %.3e)"
                      % (v, nm, d.max(), rel.max(), d.max() / big, nb, r[k].sum(), o[k].sum(), o[k].sum() - r[k].sum()))
                summary["%s/%s/%d" % (line, v, k)] = {"max_abs": float(d.max()), "max_rel": float(rel.max()), "bins_over_1e-9": nb}
    if a.summary:
        json.dump(summary, open(a.summary, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
