# -*- coding: utf-8 -*-
"""Second look at the two points between which the centre of run BEY_a alternates: which bins of the second
reference model change their number of entries (or their sum of weights) between the two points.
Works in the copy of studies/G3 (argument 1); writes one JSON next to itself.  A probe, not a result.

usage: python -B diagnose2.py <copy of studies/G3>
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COPY = os.path.abspath(sys.argv[1])
sys.path.insert(0, COPY)
sys.stdout.reconfigure(encoding="utf-8")

import g3  # noqa: E402

C, G, G3, GG = g3.C, g3.G, g3.G3, g3.GG
PARS = list(g3.PARS)


def main():
    ctx = g3.context()
    cfg = g3.load_cfg("K")
    vm = g3.load_vm()[0]
    ref2 = g3.ref_models("ref2", ctx)
    stat2 = C.ref2_stat_fn({r: ref2[r] for r in cfg["which"]}, cfg["used"])
    get = g3.lazy_refs(("ref1", "ref2"), ctx, "ZJ")
    get.box["refs"] = [g3.ref_models("ref1", ctx), ref2]
    rec = C.recompute_fn(cfg, get, vm)
    theta_star = g3.both_groups("a", 5.0) * cfg["prior"]
    path = []

    def fn(t):
        path.append(np.array(t, dtype=np.float64))
        return stat2(t)

    with np.errstate(divide="ignore", invalid="ignore"):
        s_obs = stat2(G.theta_array(theta_star))
        c = G3.fit3(s_obs, fn, cfg["J"], cfg["C"], cfg["prior"], cfg["err"], max_fits=12, tol=1.0e-3, recompute=rec)
    p_a, p_b = path[-1], c["theta_hat"]            # the two points of the cycle
    out = {"point_a": [float(v) for v in p_a], "point_b": [float(v) for v in p_b],
           "difference_in_errors": [float("{:.3e}".format(v)) for v in (p_b - p_a) / c["err"]]}
    for res in cfg["which"]:
        sa = np.asarray(GG.model_sums(ref2[res], p_a), dtype=np.float64)
        sb = np.asarray(GG.model_sums(ref2[res], p_b), dtype=np.float64)
        dn = sb[:, -1] - sa[:, -1]
        dw = sb[:, 0] - sa[:, 0]
        rows = np.flatnonzero(dn != 0)
        out[res] = {"bins": int(sa.shape[0]), "entries_total_a": float(sa[:, -1].sum()), "entries_total_b": float(sb[:, -1].sum()),
                    "bins_whose_entries_change": [int(v) for v in rows], "change_of_entries": [float(v) for v in dn[rows]],
                    "entries_in_those_bins": [float(v) for v in sa[rows, -1]],
                    "largest_relative_change_of_the_weight_sum_elsewhere": float(np.max(np.abs(np.delete(dw, rows)) / np.maximum(np.delete(sa[:, 0], rows), 1e-300))) if rows.size < sa.shape[0] else None}
        print(res, json.dumps(out[res], ensure_ascii=False))
    print("difference_in_errors", out["difference_in_errors"])
    with open(os.path.join(HERE, "diagnosis2_BEY_a.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
