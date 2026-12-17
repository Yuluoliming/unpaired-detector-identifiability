# -*- coding: utf-8 -*-
"""Kit of DSREV1 (NOT part of the payload): compare a folder of implementer outputs with the existing arrays.

usage:  python -B compare.py <folder of implementer outputs> [--report report.json]
        python -B compare.py --self                    # the existing arrays against themselves: every difference must be exactly 0
What it does, per entry of reference_index.json:
  integer / boolean arrays : the number of unequal elements (exact);
  float arrays             : the number of unequal elements, the largest absolute difference, the largest absolute difference over the largest
                             |reference| of the array, the largest relative difference |d|/|ref| over the elements with ref != 0; no verdict;
  sums (shape (10, 9216, 4, 8)): the same per (window, sum index) slice, in the report file;
  tables of pairs          : rows are aligned by `entry`; the counts of rows only on one side are reported, the columns are compared on the common rows;
  json counts              : every leaf compared exactly.
dtype and shape are compared and reported for every array.  Nothing here judges a float difference: the person reading the report does.
Entries marked "cross" are informational and are skipped by --self.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding="utf-8")


def float_stats(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    out = {"unequal": int(np.sum(~((a == b) | (np.isnan(a) & np.isnan(b))))), "nan_pattern_equal": bool(np.array_equal(np.isnan(a), np.isnan(b)))}
    fin = np.isfinite(a) & np.isfinite(b)
    if fin.any():
        d = np.abs(a[fin] - b[fin])
        sc = float(np.max(np.abs(b[fin])))
        out.update(max_abs=float(d.max()), max_abs_ref=sc, max_abs_over_max_ref=float(d.max() / sc) if sc > 0 else (0.0 if d.max() == 0 else float("inf")))
        nz = b[fin] != 0
        out["max_rel_where_ref_nonzero"] = float(np.max(d[nz] / np.abs(b[fin][nz]))) if nz.any() else 0.0
        out["unequal_where_ref_zero"] = int(np.sum(d[~nz] != 0))
    else:
        out.update(max_abs=0.0, max_abs_ref=0.0, max_abs_over_max_ref=0.0, max_rel_where_ref_nonzero=0.0, unequal_where_ref_zero=0)
    return out


def cmp_array(a, b, slices=False):
    r = {"shape_impl": list(a.shape), "shape_ref": list(b.shape), "dtype_impl": str(a.dtype), "dtype_ref": str(b.dtype)}
    r["shape_equal"], r["dtype_equal"] = a.shape == b.shape, a.dtype == b.dtype
    if not r["shape_equal"]:
        return r
    if b.dtype.kind in "biu" and a.dtype.kind in "biu":
        r["unequal"] = int(np.sum(a != b))
    else:
        r.update(float_stats(a, b))
        if slices and b.ndim == 4:
            r["slices"] = {"w%d_a%d" % (w, k): float_stats(a[:, :, w, k], b[:, :, w, k]) for w in range(b.shape[2]) for k in range(b.shape[3])}
    return r


def cmp_table(imp, ref, key, arrays):
    out = {"columns": {}}
    ei, er = np.asarray(imp[key]), np.asarray(ref[key])
    out["rows_impl"], out["rows_ref"] = int(ei.size), int(er.size)
    if ei.size == er.size and np.array_equal(ei, er):
        sel_i = sel_r = slice(None)
        out["rows_only_impl"] = out["rows_only_ref"] = 0
    else:
        common, ii, ir = np.intersect1d(ei, er, return_indices=True)
        out["rows_only_impl"], out["rows_only_ref"], out["rows_common"] = int(ei.size - common.size), int(er.size - common.size), int(common.size)
        out["entry_unique_impl"], out["entry_unique_ref"] = bool(np.unique(ei).size == ei.size), bool(np.unique(er).size == er.size)
        sel_i, sel_r = ii, ir
    for k in arrays:
        if k not in imp.files:
            out["columns"][k] = {"missing": True}
            continue
        out["columns"][k] = cmp_array(np.asarray(imp[k])[sel_i], np.asarray(ref[k])[sel_r])
    out["extra_columns_impl"] = sorted(set(imp.files) - set(ref.files))
    return out


def cmp_json(a, b, path=""):
    if isinstance(b, dict):
        r = {}
        for k in b:
            r[k] = cmp_json(a.get(k, "MISSING") if isinstance(a, dict) else "MISSING", b[k], path + "/" + k)
        return r
    return {"impl": a, "ref": b, "equal": a == b}


def summarise(name, r, lines):
    def one(tag, c):
        if c.get("missing"):
            lines.append("  %-14s MISSING" % tag)
        elif not c.get("shape_equal", True):
            lines.append("  %-14s SHAPE %s vs %s" % (tag, c["shape_impl"], c["shape_ref"]))
        elif "max_abs" in c:
            lines.append("  %-14s dtype %s unequal %-9d max|d| %.3e  max|d|/max|ref| %.3e  max rel %.3e" % (tag, "=" if c["dtype_equal"] else "%s!=%s" % (c["dtype_impl"], c["dtype_ref"]), c["unequal"], c["max_abs"], c["max_abs_over_max_ref"], c["max_rel_where_ref_nonzero"]))
        else:
            lines.append("  %-14s dtype %s unequal %d" % (tag, "=" if c["dtype_equal"] else "%s!=%s" % (c["dtype_impl"], c["dtype_ref"]), c["unequal"]))
    lines.append(name)
    if "columns" in r:
        lines.append("  rows impl %d ref %d only-impl %d only-ref %d" % (r["rows_impl"], r["rows_ref"], r["rows_only_impl"], r["rows_only_ref"]))
        for k, c in r["columns"].items():
            one(k, c)
        if r["extra_columns_impl"]:
            lines.append("  extra columns in impl: %s" % r["extra_columns_impl"])
    elif "arrays" in r:
        for k, c in r["arrays"].items():
            one(k, c)


def flat_json(r, lines, pre=""):
    for k, v in r.items():
        if "equal" in v and "impl" in v:
            lines.append("  %s%-48s impl %s  ref %s  %s" % (pre, k, v["impl"], v["ref"], "equal" if v["equal"] else "DIFFERENT"))
        else:
            flat_json(v, lines, pre + k + "/")


def main():
    args = sys.argv[1:]
    selfmode = "--self" in args
    rep_path = args[args.index("--report") + 1] if "--report" in args else os.path.join(HERE, "compare_report%s.json" % ("_self" if selfmode else ""))
    folder = None if selfmode else next(a for a in args if not a.startswith("--") and a != rep_path)
    index = json.load(open(os.path.join(HERE, "reference_index.json"), encoding="utf-8"))
    refcounts = json.load(open(os.path.join(HERE, "reference_counts.json"), encoding="utf-8"))
    report, lines = {}, []
    for e in index:
        if selfmode and e.get("cross"):
            continue
        name = e["output"]
        label = name + (" [vs %s]" % os.path.basename(e["reference"]) if e["kind"] in ("sums_foldsum",) else "")
        if e["kind"] == "json":
            ref = refcounts[name]
            imp_path = os.path.join(HERE, "reference_counts.json") if selfmode else os.path.join(folder, name)
            if not os.path.exists(imp_path):
                report[label] = {"missing": True}; lines.append(label + "\n  MISSING"); continue
            imp = refcounts[name] if selfmode else json.load(open(imp_path, encoding="utf-8"))
            r = cmp_json(imp, ref)
            report[label] = r
            lines.append(label); flat_json(r, lines)
            continue
        imp_path = e["reference"] if selfmode else os.path.join(folder, name)
        if not os.path.exists(imp_path):
            report[label] = {"missing": True}; lines.append(label + "\n  MISSING"); continue
        imp, ref = np.load(imp_path), np.load(e["reference"])
        if e["kind"] == "table":
            r = cmp_table(imp, ref, e["key"], e["arrays"])
        else:
            r = {"arrays": {}}
            for k in e["arrays"]:
                if k not in imp.files:
                    r["arrays"][k] = {"missing": True}; continue
                a, b = np.asarray(imp[k]), np.asarray(ref[k])
                if e["kind"] == "sums_foldsum":
                    a, b = a.sum(axis=0), b.sum(axis=0)
                r["arrays"][k] = cmp_array(a, b, slices=e["kind"] in ("sums", "sums_foldsum"))
            r["extra_arrays_impl"] = sorted(set(imp.files) - set(ref.files))
        report[label] = r
        summarise(label, r, lines)
    print("\n".join(lines))
    json.dump(report, open(rep_path, "w", encoding="utf-8"), indent=1)
    print("report written to", rep_path)
    if selfmode:
        bad = 0
        def walk(x):
            nonlocal bad
            if isinstance(x, dict):
                if x.get("unequal", 0) or x.get("missing") or x.get("equal") is False or x.get("max_abs", 0.0) != 0.0 or x.get("shape_equal") is False or x.get("dtype_equal") is False:
                    bad += 1
                for v in x.values():
                    walk(v)
        walk(report)
        print("SELF-CHECK: %d entries with a non-zero difference (0 expected)" % bad)


if __name__ == "__main__":
    main()
