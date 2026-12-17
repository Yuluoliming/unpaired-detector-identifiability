# -*- coding: utf-8 -*-
"""Known-answer check of deviation D1 on the path the rerun will take: the centre of run BEY_a (the one that
stopped the first formal run) and of run BEY_kappa, computed with the new g3core.py on the copy of studies/G3
(the models and configurations of the first formal run; no pseudo-experiment exists there).

Expected: BEY_a is taken as a midpoint, equal to the midpoint of the two points that the read-only diagnosis
found, half distance 0.00089 errors; BEY_kappa reaches 1e-3 and is equal, bit for bit, to what the old g3core.py
returns.  A probe ("my check"): nothing here is a result.

usage: python -B check_bey_on_copy.py <copy of studies/G3> <new g3core.py> <diagnosis2_BEY_a.json>
"""
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COPY, NEW, DIAG = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3])
sys.path.insert(0, COPY)
sys.stdout.reconfigure(encoding="utf-8")

import g3  # noqa: E402  (the driver of the first formal run, from the copy)

spec = importlib.util.spec_from_file_location("g3core_d1", NEW)
N = importlib.util.module_from_spec(spec)
spec.loader.exec_module(N)
OLD = g3.C


def main():
    ctx = g3.context()
    cfg = g3.load_cfg("K")
    vm = g3.load_vm()[0]
    ref2 = g3.ref_models("ref2", ctx)
    stat2 = OLD.ref2_stat_fn({r: ref2[r] for r in cfg["which"]}, cfg["used"])
    get = g3.lazy_refs(("ref1", "ref2"), ctx, "ZJ")
    get.box["refs"] = [g3.ref_models("ref1", ctx), ref2]
    out = {}

    # BEY_kappa: reached; new against old
    theta = g3.both_groups("kappa", 5.0) * cfg["prior"]
    c_new = N.centre(theta, stat2, cfg, N.recompute_fn(cfg, get, vm), label="BEY_kappa")
    c_old = OLD.centre(theta, stat2, cfg, OLD.recompute_fn(cfg, get, vm))
    out["BEY_kappa"] = {"new_is_a_midpoint": bool("midpoint" in c_new), "n_fits": [int(c_new["n_fits"]), int(c_old["n_fits"])],
                        "theta_hat_bit_identical": bool(np.array_equal(c_new["theta_hat"], c_old["theta_hat"])),
                        "chi2_bit_identical": bool(c_new["chi2"] == c_old["chi2"] and c_new["chi2_exact"] == c_old["chi2_exact"]),
                        "err_bit_identical": bool(np.array_equal(c_new["err"], c_old["err"])),
                        "moves_bit_identical": bool(c_new["moves"] == c_old["moves"])}
    # the sums on the graphics card are not made in a fixed order, so two calls of the same code differ in the
    # last digits: the old code is called a second time, and new against old is read next to old against old
    c_old2 = OLD.centre(theta, stat2, cfg, OLD.recompute_fn(cfg, get, vm))

    def far(x, y):
        return {"theta_hat_in_errors": float(np.max(np.abs(x["theta_hat"] - y["theta_hat"]) / y["err"])),
                "err_relative": float(np.max(np.abs(x["err"] / y["err"] - 1.0))), "chi2_exact_relative": float(abs(x["chi2_exact"] / y["chi2_exact"] - 1.0)),
                "moves_largest_difference": float(np.max(np.abs(np.array(x["moves"]) - np.array(y["moves"])))) if len(x["moves"]) == len(y["moves"]) else None}

    out["BEY_kappa"]["new_against_old"] = far(c_new, c_old)
    out["BEY_kappa"]["old_against_old_called_again"] = far(c_old2, c_old)
    out["BEY_kappa"]["pass"] = bool(not out["BEY_kappa"]["new_is_a_midpoint"] and c_new["n_fits"] == c_old["n_fits"]
                                    and out["BEY_kappa"]["new_against_old"]["theta_hat_in_errors"] < 1.0e-6
                                    and out["BEY_kappa"]["new_against_old"]["err_relative"] < 1.0e-6)

    # BEY_a: the old core stops; the new one takes the midpoint
    theta = g3.both_groups("a", 5.0) * cfg["prior"]
    try:
        OLD.centre(theta, stat2, cfg, OLD.recompute_fn(cfg, get, vm))
        old_stops = False
    except RuntimeError as exc:
        old_stops = "did not reach 1e-3" in str(exc)
    c = N.centre(theta, stat2, cfg, N.recompute_fn(cfg, get, vm), label="BEY_a")
    d = json.load(open(DIAG, encoding="utf-8"))
    pa, pb = np.array(d["point_a"]), np.array(d["point_b"])
    note = c.get("midpoint", {})
    err = np.asarray(c["err"])
    out["BEY_a"] = {"old_core_stops": bool(old_stops), "new_is_a_midpoint": bool("midpoint" in c), "n_fits": int(c["n_fits"]),
                    "recomputed": bool(c["recomputed"]),
                    "largest_half_distance": note.get("largest_half_distance"), "limit": N.HALF_DISTANCE_LIMIT,
                    "half_distance_in_errors": [float("{:.3e}".format(v)) for v in note.get("half_distance_in_errors", [])],
                    "points_two_fits_apart_differ_by": note.get("points_two_fits_apart_differ_by"),
                    "midpoint_minus_midpoint_of_the_diagnosis_in_errors": float(np.max(np.abs(c["theta_hat"] - 0.5 * (pa + pb)) / err)),
                    "midpoint_minus_point_a_in_errors": float(np.max(np.abs(c["theta_hat"] - note["point_a"]) / err)) if note else None,
                    "midpoint_minus_point_b_in_errors": float(np.max(np.abs(c["theta_hat"] - note["point_b"]) / err)) if note else None,
                    "chi2_exact_at_b": note.get("chi2_exact_at_b"), "chi2_exact_at_the_midpoint": note.get("chi2_exact_at_the_midpoint"),
                    "midpoints_logged": len(N.MIDPOINTS)}
    a = out["BEY_a"]
    a["pass"] = bool(a["old_core_stops"] and a["new_is_a_midpoint"] and a["largest_half_distance"] <= N.HALF_DISTANCE_LIMIT
                     and a["midpoint_minus_midpoint_of_the_diagnosis_in_errors"] < 1.0e-9 and a["midpoints_logged"] == 1
                     and abs(a["midpoint_minus_point_a_in_errors"] - a["largest_half_distance"]) < 1.0e-12)
    out["all_pass"] = bool(out["BEY_kappa"]["pass"] and a["pass"])
    print(json.dumps(out, ensure_ascii=False, indent=1))
    with open(os.path.join(HERE, "check_bey_on_copy.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
