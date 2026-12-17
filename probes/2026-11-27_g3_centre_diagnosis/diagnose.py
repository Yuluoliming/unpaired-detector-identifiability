# -*- coding: utf-8 -*-
"""Diagnosis of the stop of the formal G3 run in step CEN (run BEY_a: the expected centre did not reach
1e-3 sqrt(V_tot) in 15 fits).  Read-only with respect to studies/G3: this script works in a copy of that
folder (argument 1) and writes one JSON next to itself.  It repeats the centre of the named runs with the
same reference models and records the path of the iteration.  Nothing here is a result of the task.

usage: python -B diagnose.py <copy of studies/G3> <run> [<run> ...]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COPY = os.path.abspath(sys.argv[1])
sys.path.insert(0, COPY)
sys.stdout.reconfigure(encoding="utf-8")

import g3  # noqa: E402  (the driver of the copy; SANDBOX is 0 unless the environment says otherwise)

C, G, G3 = g3.C, g3.G, g3.G3
PARS = list(g3.PARS)


def main():
    names = sys.argv[2:]
    ctx = g3.context()
    cfg = g3.load_cfg("K")
    vm = g3.load_vm()[0]
    ref2 = g3.ref_models("ref2", ctx)
    stat2 = C.ref2_stat_fn({r: ref2[r] for r in cfg["which"]}, cfg["used"])
    get = g3.lazy_refs(("ref1", "ref2"), ctx, "ZJ")
    get.box["refs"] = [None, ref2]
    out = {}
    for name in names:
        kind = name.split("_", 1)[1]
        theta_star = g3.both_groups(kind, 5.0) * cfg["prior"]
        if get.box["refs"][0] is None:
            get.box["refs"][0] = g3.ref_models("ref1", ctx)
        rec = C.recompute_fn(cfg, get, vm)
        path = []

        def fn(t, path=path):
            path.append(np.array(t, dtype=np.float64))
            return stat2(t)

        with np.errstate(divide="ignore", invalid="ignore"):
            s_obs = stat2(G.theta_array(theta_star))
            c = G3.fit3(s_obs, fn, cfg["J"], cfg["C"], cfg["prior"], cfg["err"], max_fits=40, tol=1.0e-3, recompute=rec,
                        exact_chi2=False)
        err = c["err"]
        pts = np.array(path + [c["theta_hat"]])
        steps = np.diff(pts, axis=0) / err
        k = int(np.argmax(np.abs(steps[-1])))
        last = pts[-9:]
        # is the tail a cycle of two points?  compare points two apart
        two_apart = float(np.max(np.abs(last[2:] - last[:-2]) / err))
        mid = 0.5 * (pts[-1] + pts[-2])
        with np.errstate(divide="ignore", invalid="ignore"):
            s_a, s_b = stat2(pts[-1]), stat2(pts[-2])
        changed = np.flatnonzero(s_a != s_b)
        out[name] = {
            "moves_in_units_of_the_error": [float("{:.3e}".format(m)) for m in c["moves"]],
            "n_fits_after_recomputation": int(c["n_fits"]), "recomputed": bool(c["recomputed"]), "converged_in_40": bool(c["converged"]),
            "parameter_with_the_largest_last_step": PARS[k],
            "last_steps_of_that_parameter": [float("{:.3e}".format(v)) for v in steps[-8:, k]],
            "last_steps_all_parameters": [[float("{:.2e}".format(v)) for v in row] for row in steps[-2:]],
            "largest_difference_between_points_two_fits_apart": two_apart,
            "half_distance_between_the_two_points_per_parameter": [float("{:.2e}".format(v)) for v in 0.5 * np.abs(pts[-1] - pts[-2]) / err],
            "midpoint": [float(v) for v in mid],
            "statistics_that_differ_between_the_two_points": int(changed.size),
            "indices_of_those_statistics": [int(v) for v in changed[:20]],
            "error_used": [float(v) for v in err],
        }
        print(name, json.dumps({k2: v for k2, v in out[name].items() if k2 not in ("midpoint", "error_used")}, ensure_ascii=False))
    with open(os.path.join(HERE, "diagnosis_{}.json".format("_".join(names))), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
