# -*- coding: utf-8 -*-
"""Regression check of the payload with deviation D1 against the payload of the first formal run, on a sandbox
run-through with the same (sandbox) seeds: every stored array of the pseudo-experiments and every number of
the step files must be equal, bit for bit, where no centre was taken as a midpoint.

usage: python -B compare_with_old.py <folder of the new run-through> <folder of the old run-through>
Fields that exist only in the new files (those of deviation D1) are listed, not compared.  The copies of the
payload and the task name differ by construction and are left out.  A probe: nothing here is a result.
"""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
NEW, OLD = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
SKIP = {"frozen", "seconds", "time", "started", "finished", "sha256", "host"}
# The sums on the graphics card are not made in a fixed order: two runs of the same code differ in the last
# digits.  Numbers are therefore called equal when they agree to REL (relative) or ABS (absolute); the largest
# relative difference met and the number of values that are not bit-identical are reported.
REL, ABS = 1.0e-6, 1.0e-9
LARGEST, N_ROUND = [0.0], [0]


def walk(a, b, where, diffs, only_new):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in SKIP:
                continue
            if k not in b:
                only_new.add(where.split("/")[0] + ":" + k)
            else:
                walk(a[k], b[k], where + "/" + k, diffs, only_new)
        for k in b:
            if k not in a and k not in SKIP:
                diffs.append(where + "/" + k + " (missing in the new file)")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(where + " (length {} against {})".format(len(a), len(b)))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, where + "/" + str(i), diffs, only_new)
    else:
        same = (a == b) or (isinstance(a, float) and isinstance(b, float) and a != a and b != b)
        if not same and isinstance(a, float) and isinstance(b, float):
            rel = abs(a - b) / max(abs(a), abs(b), 1.0e-300)
            if abs(a - b) >= ABS:
                LARGEST[0] = max(LARGEST[0], rel)
            N_ROUND[0] += 1
            same = rel < REL or abs(a - b) < ABS
        if not same:
            diffs.append("{}: {} against {}".format(where, a, b))


def main():
    out = {"new": NEW, "old": OLD, "json": {}, "npz": {}}
    diffs, only_new = [], set()
    for p in sorted(glob.glob(os.path.join(OLD, "S*.json"))):
        name = os.path.basename(p)
        q = os.path.join(NEW, name)
        if not os.path.exists(q):
            out["json"][name] = "missing in the new run-through"
            diffs.append(name + " missing")
            continue
        before = len(diffs)
        walk(json.load(open(q, encoding="utf-8")), json.load(open(p, encoding="utf-8")), name, diffs, only_new)
        out["json"][name] = "equal" if len(diffs) == before else "{} differences".format(len(diffs) - before)
    # pseudo-experiment files of one run may be cut into a different number of pieces (pe_<run>_<lo>_<hi>.npz):
    # the pieces of a run are joined in the order of b before they are compared; other files one to one
    def groups(folder):
        g = {}
        for p in sorted(glob.glob(os.path.join(folder, "parts", "*.npz"))):
            name = os.path.basename(p)[:-4]
            key = name.rsplit("_", 2)[0] if name.startswith("pe_") else name
            g.setdefault(key, []).append(p)
        return g

    def joined(paths):
        parts = [np.load(p, allow_pickle=False) for p in paths]
        if len(parts) == 1:
            return {k: parts[0][k] for k in parts[0].files}
        n = [int(x["b"].size) for x in parts]
        res = {}
        for k in parts[0].files:
            if all(x[k].ndim >= 1 and x[k].shape[0] == m for x, m in zip(parts, n)):
                res[k] = np.concatenate([x[k] for x in parts], axis=0)
            else:
                if not all(np.array_equal(x[k], parts[0][k]) for x in parts[1:]):
                    raise RuntimeError("pieces of one run disagree in " + k)
                res[k] = parts[0][k]
        order = np.argsort(res["b"], kind="stable")
        return {k: (v[order] if (v.ndim >= 1 and v.shape[0] == order.size and k in parts[0].files and parts[0][k].shape[0] == n[0]) else v) for k, v in res.items()}

    g_new, g_old = groups(NEW), groups(OLD)
    n_files = n_arrays = 0
    for key in sorted(g_old):
        if key not in g_new:
            diffs.append("parts/" + key + " missing")
            continue
        x, y = joined(g_new[key]), joined(g_old[key])
        n_files += 1
        if sorted(x) != sorted(y):
            diffs.append("parts/{}: arrays {} against {}".format(key, sorted(x), sorted(y)))
            continue
        for k in y:
            n_arrays += 1
            if x[k].shape != y[k].shape:
                diffs.append("parts/{}: array {} (shape)".format(key, k))
            elif x[k].dtype.kind == "f":
                if not np.array_equal(x[k], y[k], equal_nan=True):
                    N_ROUND[0] += int(np.sum(x[k] != y[k]))
                    with np.errstate(divide="ignore", invalid="ignore"):
                        rel = np.nan_to_num(np.abs(x[k] - y[k]) / np.maximum(np.abs(x[k]), np.abs(y[k])), nan=0.0)
                    bad = (rel >= REL) & (np.abs(x[k] - y[k]) >= ABS)
                    LARGEST[0] = max(LARGEST[0], float(rel[np.abs(x[k] - y[k]) >= ABS].max()) if np.any(np.abs(x[k] - y[k]) >= ABS) else 0.0)
                    if np.any(bad) or not np.array_equal(np.isnan(x[k]), np.isnan(y[k])):
                        diffs.append("parts/{}: array {} (largest relative difference {:.2e})".format(key, k, float(rel.max())))
            elif not np.array_equal(x[k], y[k]):
                diffs.append("parts/{}: array {}".format(key, k))
    out["npz"] = {"runs_or_files_compared": n_files, "arrays_compared": n_arrays, "only_in_the_new": sorted(set(g_new) - set(g_old))}
    out["fields_only_in_the_new_files"] = sorted(only_new)
    out["values_not_bit_identical"] = N_ROUND[0]
    out["largest_relative_difference_above_the_absolute_floor"] = LARGEST[0]
    out["called_equal_within"] = {"relative": REL, "absolute": ABS}
    out["differences"] = diffs[:60]
    out["n_differences"] = len(diffs)
    out["equal"] = bool(len(diffs) == 0)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    with open(os.path.join(HERE, "compare_{}_with_{}.json".format(os.path.basename(NEW), os.path.basename(OLD))), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
