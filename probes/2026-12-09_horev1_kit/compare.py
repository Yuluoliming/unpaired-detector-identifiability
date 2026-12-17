# -*- coding: utf-8 -*-
"""Compares an implementer's HOREV1 output (JSON in the schema of SPEC.md, optionally the curves npz) with the reference.
It REPORTS; it does not judge with a hand-set line.
usage: python -B compare.py IMPL.json [--curves IMPL_curves.npz] [--ref reference_results.json] [--refcurves reference_curves.npz] [--out report.json]
Per configuration / variant it reports
  delta, s   largest |difference| in units of the reference's quoted error of that cell (cells with a finite reference error),
             and largest absolute difference; the same restricted to the cells that carry no reference flag ("clean cells": not in the
             configuration's excluded list, no variant of the configuration at a bound or without an error in that cell)
  errors     largest relative difference of err_delta1e4, err_s (finite in both), and whether the finite / NaN pattern is identical
  chi2       largest absolute difference of fixed_chi2 and of the closure chi2 (the latter is computed at the implementation's own best point)
  yields     largest relative difference of the fixed-fit yields, k0, k1 (k0, k1 relative to the larger of |ref|, 1e-12 and the yields' scale)
  flags      excluded_cells identical or not; at_bound flags identical or not (cells listed)
  combined   differences of the combined delta and s in units of the reference's combined error; chi2 of the fixed-template sums (absolute)
  curves     largest absolute difference of mu, bkg, var, lines per (configuration, variant, cell) if the npz is given
"""
import argparse
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def f(x):
    return float("nan") if x is None else float(x)


def fin(x):
    return x == x and abs(x) != float("inf")


def clean_cells(ref_conf):
    flagged = set(ref_conf["excluded_cells"])
    for v, rv in ref_conf["variants"].items():
        for k, r in rv["cells"].items():
            if r["at_bound"] or not fin(f(r["err_delta1e4"])) or not fin(f(r["err_s"])):
                flagged.add(k)
    return flagged


def compare(impl, ref, impl_curves=None, ref_curves=None):
    rep = {"missing": [], "configurations": {}}
    for cid, rc in ref["configurations"].items():
        ic = impl.get("configurations", {}).get(cid)
        if ic is None:
            rep["missing"].append(cid)
            continue
        flagged = clean_cells(rc)
        out = {"excluded_cells_identical": ic.get("excluded_cells") == rc["excluded_cells"], "excluded_ref": rc["excluded_cells"], "excluded_impl": ic.get("excluded_cells"),
               "flagged_cells_in_reference": sorted(flagged, key=int), "variants": {}}
        if rc.get("pt_weights"):
            w = 0.0
            for c, d in rc["pt_weights"].items():
                for l, a in d.items():
                    w = max(w, float(np.max(np.abs(np.array(ic["pt_weights"][c][l]) - np.array(a)))))
            out["pt_weights_largest_abs_difference"] = w
        for v, rv in rc["variants"].items():
            iv = ic.get("variants", {}).get(v)
            if iv is None:
                rep["missing"].append("%s/%s" % (cid, v))
                continue
            acc = {k: [] for k in ("dd_err", "ds_err", "dd_abs", "ds_abs", "dd_err_clean", "ds_err_clean", "dd_abs_clean", "ds_abs_clean", "e_d", "e_s", "fixed_chi2", "chi2", "chi2_clean",
                                   "yield", "k0", "k1", "cyield", "ck0", "ck1")}
            nanpat, boundflags = [], []
            for k, r in rv["cells"].items():
                i = iv["cells"].get(k)
                if i is None:
                    rep["missing"].append("%s/%s/%s" % (cid, v, k))
                    continue
                ed, es = f(r["err_delta1e4"]), f(r["err_s"])
                dd, ds = abs(f(i["delta1e4"]) - f(r["delta1e4"])), abs(f(i["s"]) - f(r["s"]))
                acc["dd_abs"].append(dd), acc["ds_abs"].append(ds)
                if fin(ed):
                    acc["dd_err"].append(dd / ed)
                if fin(es):
                    acc["ds_err"].append(ds / es)
                if k not in flagged:
                    acc["dd_abs_clean"].append(dd), acc["ds_abs_clean"].append(ds)
                    acc["dd_err_clean"].append(dd / ed), acc["ds_err_clean"].append(ds / es)
                    acc["chi2_clean"].append(abs(f(i["chi2"]) - f(r["chi2"])))
                for q, key in (("err_delta1e4", "e_d"), ("err_s", "e_s")):
                    a, b = f(r[q]), f(i.get(q))
                    nanpat.append(fin(a) == fin(b))
                    if fin(a) and fin(b):
                        acc[key].append(abs(b - a) / abs(a))
                if bool(i.get("at_bound")) != bool(r["at_bound"]):
                    boundflags.append(k)
                acc["fixed_chi2"].append(abs(f(i["fixed_chi2"]) - f(r["fixed_chi2"])))
                acc["chi2"].append(abs(f(i["chi2"]) - f(r["chi2"])))
                for pre, ky, kk0, kk1 in (("", "yield", "k0", "k1"), ("c", "cyield", "ck0", "ck1")):
                    ry, iy = np.array(r[("closure" if pre else "fixed") + "_yields"], float), np.array(i[("closure" if pre else "fixed") + "_yields"], float)
                    scale = np.max(np.abs(ry))
                    acc[ky].append(float(np.max(np.abs(iy - ry) / np.maximum(np.abs(ry), 1e-12))))
                    for q, kq in (("k0", kk0), ("k1", kk1)):
                        a, b = r[("closure" if pre else "fixed") + "_" + q], i[("closure" if pre else "fixed") + "_" + q]
                        acc[kq].append(abs(b - a) / max(abs(a), 1e-12 * scale, 1e-12))
            m = lambda a: (max(a) if a else None)
            comb = {}
            for q in ("combined_delta1e4", "combined_s"):
                a, b = rv[q], iv[q]
                comb[q] = {"mean_difference_in_ref_errors": abs(b["mean"] - a["mean"]) / a["err"], "mean_abs_difference": abs(b["mean"] - a["mean"]),
                           "err_relative_difference": abs(b["err"] - a["err"]) / a["err"], "chi2_abs_difference": abs(b["chi2"] - a["chi2"]), "ndf_identical": b["ndf"] == a["ndf"]}
            out["variants"][v] = {
                "delta_largest_in_ref_errors": m(acc["dd_err"]), "s_largest_in_ref_errors": m(acc["ds_err"]),
                "delta_largest_abs": m(acc["dd_abs"]), "s_largest_abs": m(acc["ds_abs"]),
                "delta_largest_in_ref_errors_clean_cells": m(acc["dd_err_clean"]), "s_largest_in_ref_errors_clean_cells": m(acc["ds_err_clean"]),
                "delta_largest_abs_clean_cells": m(acc["dd_abs_clean"]), "s_largest_abs_clean_cells": m(acc["ds_abs_clean"]),
                "err_delta_largest_relative": m(acc["e_d"]), "err_s_largest_relative": m(acc["e_s"]), "err_finite_pattern_identical": bool(all(nanpat)),
                "fixed_chi2_largest_abs": m(acc["fixed_chi2"]), "closure_chi2_largest_abs": m(acc["chi2"]), "closure_chi2_largest_abs_clean_cells": m(acc["chi2_clean"]),
                "fixed_yields_largest_relative": m(acc["yield"]), "fixed_k0_largest_relative": m(acc["k0"]), "fixed_k1_largest_relative": m(acc["k1"]),
                "closure_yields_largest_relative": m(acc["cyield"]), "closure_k0_largest_relative": m(acc["ck0"]), "closure_k1_largest_relative": m(acc["ck1"]),
                "at_bound_flag_differs_in_cells": boundflags,
                "sum_fixed_chi2_abs_difference": abs(iv["sum_fixed_chi2"] - rv["sum_fixed_chi2"]), "sum_fixed_chi2_cells_used_abs_difference": abs(iv["sum_fixed_chi2_cells_used"] - rv["sum_fixed_chi2_cells_used"]),
                "sum_fixed_ndf_identical": iv["sum_fixed_ndf"] == rv["sum_fixed_ndf"], "combined": comb}
            if impl_curves is not None and ref_curves is not None:
                cd = {n: 0.0 for n in ("mu", "bkg", "var", "lines")}
                miss = 0
                for k in rv["cells"]:
                    for n in cd:
                        key = "%s|%s|%s|%s" % (cid, v, k, n)
                        if key not in impl_curves.files:
                            miss += 1
                            continue
                        cd[n] = max(cd[n], float(np.max(np.abs(impl_curves[key] - ref_curves[key]))))
                out["variants"][v]["curves_largest_abs_difference"] = dict(cd, missing_keys=miss)
        rep["configurations"][cid] = out
    return rep


def summary(rep):
    lines = []
    for cid, o in rep["configurations"].items():
        lines.append("%s  excluded identical: %s  (ref %s, impl %s)" % (cid, o["excluded_cells_identical"], o["excluded_ref"], o["excluded_impl"]))
        for v, d in o["variants"].items():
            g = lambda x: "none" if x is None else "%.3g" % x
            lines.append("   %-9s delta %s err (clean %s) | s %s err (clean %s) | fixed chi2 %s | closure chi2 %s | err rel %s,%s | nan-pattern %s | bound flags %s | comb delta %s s %s"
                         % (v, g(d["delta_largest_in_ref_errors"]), g(d["delta_largest_in_ref_errors_clean_cells"]), g(d["s_largest_in_ref_errors"]), g(d["s_largest_in_ref_errors_clean_cells"]),
                            g(d["fixed_chi2_largest_abs"]), g(d["closure_chi2_largest_abs"]), g(d["err_delta_largest_relative"]), g(d["err_s_largest_relative"]),
                            d["err_finite_pattern_identical"], d["at_bound_flag_differs_in_cells"] or "-",
                            g(d["combined"]["combined_delta1e4"]["mean_difference_in_ref_errors"]), g(d["combined"]["combined_s"]["mean_difference_in_ref_errors"])))
    if rep["missing"]:
        lines.append("MISSING: %s" % rep["missing"])
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("impl")
    ap.add_argument("--curves")
    ap.add_argument("--ref", default=os.path.join(HERE, "reference_results.json"))
    ap.add_argument("--refcurves", default=os.path.join(HERE, "reference_curves.npz"))
    ap.add_argument("--out")
    a = ap.parse_args()
    impl, ref = json.load(open(a.impl, encoding="utf-8")), json.load(open(a.ref, encoding="utf-8"))
    ic = np.load(a.curves) if a.curves else None
    rc = np.load(a.refcurves) if a.curves else None
    rep = compare(impl, ref, ic, rc)
    print(summary(rep))
    if a.out:
        json.dump(rep, open(a.out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
