# -*- coding: utf-8 -*-
"""Kit of HDREV1 (NOT part of the payload): compare a folder of implementer outputs with the existing arrays.

usage:  python -B compare.py <folder of implementer outputs> [--report report.json]
        python -B compare.py --self       # the existing arrays against themselves: every difference must be exactly 0
Per entry of reference_index.json:
  kind "table": rows aligned by `entry` (rows only on one side are counted; columns compared on the common rows);
  kind "hist" : arrays [impl name, reference name]: the number of unequal elements, the sum of |difference|, the largest |difference|,
                the sums of both, and the cells (first axis) holding the largest differences; histograms hold integers;
  kind "json" : every leaf of the reference compared exactly.
dtype and shape are reported for every array. Nothing here judges a difference: no hand-set line. Entries marked "cross" are informational
and are skipped by --self.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding="utf-8")


def float_stats(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    out = {"unequal": int(np.sum(~((a == b) | (np.isnan(a) & np.isnan(b)))))}
    fin = np.isfinite(a) & np.isfinite(b)
    if fin.any():
        d = np.abs(a[fin] - b[fin])
        sc = float(np.max(np.abs(b[fin])))
        nz = b[fin] != 0
        out.update(max_abs=float(d.max()), max_abs_over_max_ref=float(d.max() / sc) if sc > 0 else (0.0 if d.max() == 0 else float("inf")),
                   max_rel_where_ref_nonzero=float(np.max(d[nz] / np.abs(b[fin][nz]))) if nz.any() else 0.0)
    else:
        out.update(max_abs=0.0, max_abs_over_max_ref=0.0, max_rel_where_ref_nonzero=0.0)
    return out


def cmp_array(a, b):
    r = {"shape_impl": list(a.shape), "shape_ref": list(b.shape), "dtype_impl": str(a.dtype), "dtype_ref": str(b.dtype),
         "shape_equal": a.shape == b.shape, "dtype_equal": a.dtype == b.dtype}
    if not r["shape_equal"]:
        return r
    if a.dtype.kind in "biu" and b.dtype.kind in "biu":
        r["unequal"] = int(np.sum(a != b))
        r["max_abs"] = float(np.max(np.abs(a.astype(np.int64) - b.astype(np.int64)))) if a.size else 0.0
    else:
        r.update(float_stats(a, b))
    return r


def cmp_hist(a, b):
    r = cmp_array(a, b)
    if not r["shape_equal"]:
        return r
    d = np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))
    r.update(sum_abs_difference=float(d.sum()), sum_impl=float(np.sum(a)), sum_ref=float(np.sum(b)))
    if d.ndim >= 1 and d.sum() > 0:
        per = d.reshape(d.shape[0], -1).sum(axis=1)
        r["cells_with_difference"] = {int(c): float(per[c]) for c in np.nonzero(per)[0]}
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
        out.update(rows_only_impl=int(ei.size - common.size), rows_only_ref=int(er.size - common.size), rows_common=int(common.size))
        sel_i, sel_r = ii, ir
    for k in arrays:
        if k not in imp.files:
            out["columns"][k] = {"missing": True}
            continue
        out["columns"][k] = cmp_array(np.asarray(imp[k])[sel_i], np.asarray(ref[k])[sel_r])
    out["extra_columns_impl"] = sorted(set(imp.files) - set(ref.files))
    return out


def cmp_json(a, b):
    if isinstance(b, dict):
        return {k: cmp_json(a.get(k, "MISSING") if isinstance(a, dict) else "MISSING", b[k]) for k in b}
    return {"impl": a, "ref": b, "equal": a == b}


def line(tag, c):
    if c.get("missing"):
        return "  %-18s MISSING" % tag
    if not c.get("shape_equal", True):
        return "  %-18s SHAPE %s vs %s" % (tag, c["shape_impl"], c["shape_ref"])
    dt = "=" if c["dtype_equal"] else "%s!=%s" % (c["dtype_impl"], c["dtype_ref"])
    s = "  %-18s dtype %-18s unequal %-9d max|d| %.3e" % (tag, dt, c["unequal"], c.get("max_abs", 0.0))
    if "sum_abs_difference" in c:
        s += "  sum|d| %.1f  sums %.0f / %.0f" % (c["sum_abs_difference"], c["sum_impl"], c["sum_ref"])
    elif "max_rel_where_ref_nonzero" in c:
        s += "  max rel %.3e" % c["max_rel_where_ref_nonzero"]
    return s


def flat_json(r, lines, pre=""):
    for k, v in r.items():
        if "equal" in v and "impl" in v:
            lines.append("  %s%-44s impl %s  ref %s  %s" % (pre, k, v["impl"], v["ref"], "equal" if v["equal"] else "DIFFERENT"))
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
        label = name + (" [cross: %s]" % os.path.basename(e["reference"]) if e.get("cross") else "")
        if e["kind"] == "json":
            imp_path = os.path.join(HERE, "reference_counts.json") if selfmode else os.path.join(folder, name)
            if not os.path.exists(imp_path):
                report[label] = {"missing": True}
                lines.append(label + "\n  MISSING")
                continue
            imp = refcounts[name] if selfmode else json.load(open(imp_path, encoding="utf-8"))
            r = cmp_json(imp, refcounts[name])
            report[label] = r
            lines.append(label)
            flat_json(r, lines)
            continue
        imp_path = e["reference"] if selfmode else os.path.join(folder, name)
        if not os.path.exists(imp_path):
            report[label] = {"missing": True}
            lines.append(label + "\n  MISSING")
            continue
        imp, ref = np.load(imp_path), np.load(e["reference"])
        r = {}
        if e["kind"] == "table":
            r = cmp_table(imp, ref, e["key"], e["arrays"])
            lines.append(label)
            lines.append("  rows impl %d ref %d only-impl %d only-ref %d" % (r["rows_impl"], r["rows_ref"], r["rows_only_impl"], r["rows_only_ref"]))
            for k, c in r["columns"].items():
                lines.append(line(k, c))
        else:
            r = {"arrays": {}}
            lines.append(label)
            for ni, nr in e["arrays"]:
                if ni not in imp.files:
                    r["arrays"][ni] = {"missing": True}
                    lines.append(line(ni, {"missing": True}))
                    continue
                r["arrays"][ni] = cmp_hist(np.asarray(imp[ni]), np.asarray(ref[nr]))
                lines.append(line(ni, r["arrays"][ni]))
            r["extra_arrays_impl"] = sorted(set(imp.files) - {x[0] for x in e["arrays"]})
        report[label] = r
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
