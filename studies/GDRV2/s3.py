# -*- coding: utf-8 -*-
"""S3: the injection table of 6.5, the expected centres of 6.4 and deviation D1 (README section 4, S3)."""
import json
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import driver as D
import g3fit3 as G3
import g3fit as G

RUNS = [
    (0, "K_zero"), (1, "K_a_g0_1"), (2, "K_a_g0_2"), (3, "K_a_g0_3"), (4, "K_a_g0_4"),
    (5, "K_kappa_g0_1"), (6, "K_kappa_g0_2"), (7, "K_kappa_g0_3"), (8, "K_kappa_g0_4"),
    (9, "K_c_g0_1"), (10, "K_c_g0_2"), (11, "K_c_g0_3"), (12, "K_c_g0_4"),
    (13, "K_s_g0_1"), (14, "K_s_g0_2"), (15, "K_s_g0_3"), (16, "K_s_g0_4"),
    (17, "K_d_g0_1"), (18, "K_d_g0_2"), (19, "K_d_g0_3"), (20, "K_d_g0_4"),
    (21, "K_eps_g0_1"), (22, "K_eps_g0_2"), (23, "K_eps_g0_3"), (24, "K_eps_g0_4"),
    (25, "K_a_g1_1"), (26, "K_a_g1_2"), (27, "K_a_g1_3"), (28, "K_a_g1_4"),
    (29, "K_kappa_g1_1"), (30, "K_kappa_g1_2"), (31, "K_kappa_g1_3"), (32, "K_kappa_g1_4"),
    (33, "K_c_g1_1"), (34, "K_c_g1_2"), (35, "K_c_g1_3"), (36, "K_c_g1_4"),
    (37, "K_s_g1_1"), (38, "K_s_g1_2"), (39, "K_s_g1_3"), (40, "K_s_g1_4"),
    (41, "K_d_g1_1"), (42, "K_d_g1_2"), (43, "K_d_g1_3"), (44, "K_d_g1_4"),
    (45, "K_eps_g1_1"), (46, "K_eps_g1_2"), (47, "K_eps_g1_3"), (48, "K_eps_g1_4"),
    (49, "S_zero"), (50, "S_kappa_g0_1"), (51, "S_kappa_g0_2"), (52, "S_kappa_g0_3"), (53, "S_kappa_g0_4"),
    (54, "S_d_g0_1"), (55, "S_d_g0_2"), (56, "S_d_g0_3"), (57, "S_d_g0_4"),
    (58, "FAR_a_g0"), (59, "FAR_kappa_g0"), (60, "FAR_c_g0"), (61, "FAR_s_g0"), (62, "FAR_d_g0"),
    (63, "FAR_eps_g0"), (64, "FAR_a_g1"), (65, "FAR_kappa_g1"), (66, "FAR_c_g1"), (67, "FAR_s_g1"),
    (68, "FAR_d_g1"), (69, "FAR_eps_g1"), (70, "Z_eps_g0_prior"), (71, "BEY_a"), (72, "BEY_kappa"),
    (73, "OOF_a"), (74, "OOF_b"), (75, "OOF_c"), (76, "OOF_d")]
SIGNS = (1.0, -1.0, 1.0, -1.0)

D.setup()
cfgs = {k: D.build(k) for k in ("K", "S", "Z")}
errK, errS, errZ = cfgs["K"]["err"], cfgs["S"]["err"], cfgs["Z"]["err"]
print("err K", ["%.3e" % v for v in errK])
print("err S", ["%.3e" % v for v in errS])
print("err Z", ["%.3e" % v for v in errZ])


def theta_of(pairs):
    t = np.zeros(12)
    for p, v in pairs:
        t[p] = v
    return t


def amp(p, err):
    return min(3.0 * err[p], 0.5 * D.PRIOR[p])


# ---------------------------------------------------------------- the table (6.5)
table = {}
for idx, name in RUNS:
    table[name] = {"index": idx, "seed": 81300000 + 1000 * idx, "active": False, "n_pe": 0,
                   "theta": np.zeros(12), "inject": None, "config": None}
for idx, name in RUNS:
    e = table[name]
    if name.endswith("_zero") and name[0] in "KS":
        e.update(active=True, n_pe=200)
        e["config"] = "K" if name[0] == "K" else "S"
    elif name.startswith(("K_", "S_")) and "_g" in name:
        kind, grp, rep = name[2:].split("_")
        grp, rep = grp, int(rep)
        p = D.NAMES.index(kind + "_" + grp)
        err = errK if name[0] == "K" else errS
        e.update(active=True, n_pe=50, config="K" if name[0] == "K" else "S",
                 theta=theta_of([(p, SIGNS[rep - 1] * amp(p, err))]), inject=p)
    elif name.startswith("FAR_"):
        kind, grp = name[4:].rsplit("_", 1)
        p = D.NAMES.index(kind + "_" + grp)
        e.update(active=False, n_pe=50, config="K", theta=theta_of([(p, 10.0 * errK[p])]), inject=p)
    elif name == "Z_eps_g0_prior":
        e.update(active=True, n_pe=50, config="Z", theta=theta_of([(5, D.PRIOR[5])]), inject=5)
    elif name == "BEY_a":
        e.update(active=True, n_pe=50, config="K",
                 theta=theta_of([(0, 5.0 * D.PRIOR[0]), (6, 5.0 * D.PRIOR[6])]), inject=(0, 6))
    elif name == "BEY_kappa":
        e.update(active=True, n_pe=50, config="K",
                 theta=theta_of([(1, 5.0 * D.PRIOR[1]), (7, 5.0 * D.PRIOR[7])]), inject=(1, 7))
    elif name.startswith("OOF_"):
        e.update(active=False, n_pe=50, config="K", theta=np.zeros(12))

# ---------------------------------------------------------------- the far-from-zero list (6.5), before any run
t0 = time.time()
far = []
for idx, name in RUNS:
    e = table[name]
    if not name.startswith("FAR_"):
        continue
    p = e["inject"]
    size_ok = bool(10.0 * errK[p] <= 0.5 * D.PRIOR[p])
    centre = None
    if size_ok:
        it = D.centre(cfgs["K"], e["theta"])
        shift = float(np.max(np.abs((it["theta"] - e["theta"]) / it["err"])))
        centre = {"centre": it["theta"].tolist(), "fits": it["n_fits"], "shift": shift,
                  "is_midpoint": it["is_midpoint"], "half": it["half_distance"]}
        keep = bool(shift < 0.1)
    else:
        shift, keep = None, False
    e["far_candidate"] = {"size_ok": size_ok, "shift": shift, "kept": keep,
                          "centre": None if centre is None else centre["centre"]}
    if size_ok:
        e["far_iteration"] = it
    if keep:
        far.append(name)
    print("FAR", name, "size ok", size_ok, "shift", None if shift is None else round(shift, 4), "kept", keep, flush=True)
print("far list", far, "after", round(time.time() - t0, 1), "s")

# ---------------------------------------------------------------- the centres of the active runs
centres = {}
for idx, name in RUNS:
    e = table[name]
    if not e["active"]:
        e["active"] = name in far
        if not e["active"]:
            print("run", name, "not active", flush=True)
            continue
    t0 = time.time()
    it = e.pop("far_iteration", None) or D.centre(cfgs[e["config"]], e["theta"])
    shift = (it["theta"] - e["theta"]) / it["err"]
    e["m"] = it["theta"].tolist()
    e["err_at_centre"] = it["err"].tolist()
    e["centre_fits"] = int(it["n_fits"])
    e["centre_is_a_midpoint"] = bool(it["is_midpoint"])
    e["centre_half_distance"] = float(it["half_distance"])
    e["centre_recomputed"] = bool(it["recomputed"])
    e["shift_in_errors"] = shift.tolist()
    e["d1"] = it["d1"]
    e["centre_chi2"] = float(it["chi2"])
    centres[name] = e
    print("run %-16s fits %2d midpoint %d half %.5f  t %.1f s  shift_max %.4f" %
          (name, e["centre_fits"], e["centre_is_a_midpoint"], e["centre_half_distance"],
           time.time() - t0, float(np.max(np.abs(shift)))), flush=True)
    if len(centres) % 10 == 0:
        with open(D.OUT + r"\centres_partial.json", "w", encoding="utf-8") as fh:
            json.dump({k: {"m": v.get("m"), "fits": v.get("centre_fits")} for k, v in centres.items()}, fh)

out = {"runs": {}, "far_from_zero_list": far,
       "centres_taken_as_midpoints": [k for k, v in centres.items() if v["centre_is_a_midpoint"]],
       "injection_rule": "amplitude = min(3 errors, half a prior width), signs +1 -1 +1 -1; far from zero: "
                         "10 errors, kept when 10 errors <= half a prior width and the prior shift < 0.1 error; "
                         "beyond prior: 5 prior widths on both groups at once; eps: 1 prior width.",
       "prior": D.PRIOR.tolist(), "names": D.NAMES,
       "err": {"K": errK.tolist(), "S": errS.tolist(), "Z": errZ.tolist()}}
for idx, name in RUNS:
    e = table[name]
    out["runs"][name] = {"index": e["index"], "seed": e["seed"], "active": bool(e["active"]),
                         "n_pe": int(e["n_pe"]), "config": e["config"], "theta": e["theta"].tolist(),
                         "m": e.get("m"), "centre_fits": e.get("centre_fits"),
                         "centre_is_a_midpoint": e.get("centre_is_a_midpoint"),
                         "centre_half_distance": e.get("centre_half_distance"),
                         "centre_recomputed": e.get("centre_recomputed"),
                         "shift_in_errors": e.get("shift_in_errors"), "d1": e.get("d1"),
                         "far_candidate": e.get("far_candidate")}
with open(D.OUT + r"\centres.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1)
print("wrote centres.json; active runs", sum(1 for v in out["runs"].values() if v["active"]))

