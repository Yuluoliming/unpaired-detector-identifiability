# -*- coding: utf-8 -*-
"""FGREV1 compare: reports differences between studies/FGREV1/out_* and the reference; applies no hand-set line.

usage: python -B compare.py [--kit D:/otus_program_data/fgrev1_kit[/smoke]] [--ref D:/otus_program_data/fgrev1_ref/full/reference] [--out studies/FGREV1]
Prints, per product, the largest absolute and relative difference (and the key where it sits).  Solution differences are in
units of the posterior error of each of the 48 readings.  Judging the numbers is left to the reader.
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ARG = lambda n, d: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
KIT = ARG("--kit", "D:/otus_program_data/fgrev1_kit")
OUT = ARG("--out", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "studies", "FGREV1"))
REF = ARG("--ref", os.path.join(KIT, "reference"))   # 2026-12-09: the reference was moved out of the kit folder (D:/otus_program_data/fgrev1_ref/{full,smoke}/reference)


def diff(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return None, None, "shape %s vs %s" % (a.shape, b.shape)
    d = np.abs(a - b)
    d = np.where(np.isnan(a) & np.isnan(b), 0.0, d)
    return float(d.max()) if d.size else 0.0, float((d / np.maximum(np.abs(b), 1e-300)).max()) if d.size else 0.0, ""


def main():
    rep = {}
    f = json.load(open(os.path.join(OUT, "out_forward.json"), encoding="utf-8"))
    r = json.load(open(os.path.join(REF, "ref_forward.json"), encoding="utf-8"))
    for k in ("chi2_parts_zero", "chi2_parts_stored", "prior_stored", "rows"):
        if k == "rows":
            rep["forward.rows_equal"] = f[k] == r[k]
        else:
            a, b, s = diff(f[k], r[k])
            rep["forward." + k] = {"abs": a, "rel": b, "note": s}
    rz, oz = np.load(os.path.join(REF, "ref_blocks.npz")), np.load(os.path.join(OUT, "out_arrays.npz"))
    pairs = np.load(os.path.join(REF, "ref_pairs.npz"))
    worst = []
    for k in rz.files:
        if k not in oz.files:
            rep["arrays.reference_only_keys"] = rep.get("arrays.reference_only_keys", 0) + 1
            continue
        a, b, s = diff(oz[k], rz[k])
        worst.append((b if b is not None else np.inf, k, a, s))
    for k in pairs.files:
        if k in oz.files:
            rep["pairs.%s.n_differing" % k] = int((oz[k] != pairs[k]).sum())
        else:
            rep["pairs.missing." + k] = True
    rep["arrays.largest_relative"] = [{"key": k, "abs": a, "rel": b, "note": s} for b, k, a, s in sorted(worst, key=lambda t: -t[0])[:12]]
    gp, sp = os.path.join(OUT, "out_gradient.npz"), os.path.join(OUT, "out_solution.npz")
    gz = np.load(os.path.join(REF, "ref_gradient.npz"))
    for fn in ("out_gradient.npz", "out_gradient_fd.npz"):
        if os.path.exists(os.path.join(OUT, fn)):
            go = np.load(os.path.join(OUT, fn))
            for k in gz.files:
                if k in go.files:
                    a, b, s = diff(go[k], gz[k])
                    rep["gradient." + k] = {"abs": a, "rel": b, "note": s}
    sp_ = os.path.join(OUT, "out_step.npz")
    if os.path.exists(sp_):
        so, sr = np.load(sp_), np.load(os.path.join(REF, "ref_step.npz"))
        for k in sr.files:
            if k in so.files:
                a, b, s = diff(so[k], sr[k])
                rep["step." + k] = {"abs": a, "rel": b, "note": s}
    if os.path.exists(sp):
        sol = np.load(sp)
        stored = np.load(os.path.join(KIT, "inputs", "x_stored.npy"))
        A = np.load(os.path.join(KIT, "inputs", "functionals_A.npy"))
        sd = gz["sd48"]
        rep["solution.own_minus_stored_in_posterior_errors_max"] = float(np.max(np.abs(A @ (sol["x"] - stored)) / sd))
        rep["solution.sd48_relative_difference_max"] = float(np.max(np.abs(sol["sd48"] / sd - 1.0)))
    # Changed 2026-12-09 04:40: the report is no longer written into the implementer's folder (it was, four times, see
    # NOTES_FOR_REVIEW.md); it goes to stdout, and to --report <path> if that option is given.
    if "--report" in sys.argv:
        json.dump(rep, open(ARG("--report", ""), "w", encoding="utf-8"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
