# -*- coding: utf-8 -*-
"""(Copy of verify_g3.py for the rerun G3-r: the payload is G3Fr_payload.)
Check of the products of a G3 run by its author ("my check", not a review by a second session).

usage: python -B verify_g3.py <output folder> [seed offset: 0 for the task, 7000000 for a run-through]

It does not import g3.py or g3core.py.  From the stored pseudo-experiments (parts/pe_*.npz), the stored
configurations and S6_fullsim.json it counts every criterion of section 6.6 again with code of its own and
compares with S9_verdict.json; it also checks the copies of the payload, the seeds and the numbers of
pseudo-experiments.  Writes verify_<folder name>.json beside this file.
"""
import glob
import hashlib
import io
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PAY = os.path.join(ROOT, "task_book", "G3Fr_payload")
OUT = os.path.abspath(sys.argv[1])
OFF = int(sys.argv[2]) if len(sys.argv) > 2 else 0
PARS = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
RUNS = (["K_zero"] + ["K_%s_%d" % (p, i + 1) for p in PARS for i in range(4)] + ["S_zero"]
        + ["S_%s_%d" % (p, i + 1) for p in ("kappa_g0", "d_g0") for i in range(4)] + ["FAR_" + p for p in PARS]
        + ["Z_eps_g0_prior", "BEY_a", "BEY_kappa"] + ["OOF_" + k for k in "abcd"])


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def jload(name):
    with io.open(os.path.join(OUT, name), encoding="utf-8") as f:
        return json.load(f)


def pe(run):
    files = sorted(glob.glob(os.path.join(OUT, "parts", "pe_%s_[0-9][0-9][0-9]_[0-9][0-9][0-9].npz" % run)))
    if not files:
        return None
    zs = [dict(np.load(p)) for p in files]
    out = {k: np.concatenate([z[k] for z in zs]) for k in ("b", "theta_hat", "chi2", "n_fits", "converged", "recomputed", "n_dropped", "err")}
    out.update({"m": zs[0]["m"], "theta_star": zs[0]["theta_star"], "seed": int(zs[0]["seed"]), "files": len(files)})
    return out


def pulls(x):
    return (x["theta_hat"] - x["m"][None, :]) / x["err"]


def three(p, mean_line, lo, hi, least, n_want):
    return {"n": int(p.size), "mean": float(np.mean(p)), "in1": int(np.sum(np.abs(p) <= 1.0)), "in196": int(np.sum(np.abs(p) <= 1.96)),
            "pass": bool(p.size == n_want and abs(np.mean(p)) <= mean_line and lo <= np.sum(np.abs(p) <= 1.0) <= hi and np.sum(np.abs(p) <= 1.96) >= least)}


def same(a, b, tol=1e-9):
    """Recursive comparison of numbers, booleans and containers; returns the list of paths that differ."""
    bad = []

    def walk(x, y, path):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in x:
                if k in y:
                    walk(x[k], y[k], path + "/" + str(k))
        elif isinstance(x, (list, tuple, np.ndarray)) and isinstance(y, (list, tuple, np.ndarray)):
            xa, ya = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
            if xa.shape != ya.shape or not np.allclose(xa, ya, rtol=tol, atol=tol):
                bad.append(path)
        elif isinstance(x, (bool, np.bool_)) or isinstance(y, (bool, np.bool_)):
            if bool(x) != bool(y):
                bad.append(path)
        elif isinstance(x, (int, float, np.integer, np.floating)) and isinstance(y, (int, float, np.integer, np.floating)):
            if not np.isclose(float(x), float(y), rtol=tol, atol=tol):
                bad.append(path)
    walk(a, b, "")
    return bad


res = {"folder": OUT, "seed_offset": OFF}
s1, runs, verdict, fs, oof = jload("S1_checks.json"), jload("S4_runs.json")["runs"], jload("S9_verdict.json"), jload("S6_fullsim.json"), jload("S7_forms.json")
res["payload"] = {n: bool(sha(os.path.join(OUT, n)) == sha(os.path.join(PAY, n)) == s1["frozen"][n]) for n in ("g3.py", "g3core.py")}
P = {r: pe(r) for r in RUNS}
want_n = {r: (runs[r]["n"] if r in runs else runs["K_a_g0_1"]["n"]) for r in RUNS}
active = {r: (runs[r]["active"] if r in runs else True) for r in RUNS}
res["pseudo_experiments"] = {
    "total": int(sum(x["b"].size for x in P.values() if x is not None)),
    "every_active_run_complete": bool(all((P[r] is not None and np.array_equal(np.sort(P[r]["b"]), np.arange(want_n[r]))) for r in RUNS if active[r])),
    "no_inactive_run_has_output": bool(all(P[r] is None for r in RUNS if not active[r])),
    "seeds_as_planned": bool(all(P[r]["seed"] == 81300000 + OFF + 1000 * RUNS.index(r) for r in RUNS if P[r] is not None)),
    "seeds_distinct": bool(len({P[r]["seed"] for r in RUNS if P[r] is not None}) == sum(1 for r in RUNS if P[r] is not None)),
    "centre_and_injection_as_in_the_table": bool(all(np.allclose(P[r]["m"], runs[r]["m"], rtol=0, atol=0) and np.allclose(P[r]["theta_star"], runs[r]["theta"], rtol=0, atol=0)
                                                     for r in RUNS if P[r] is not None and r in runs)),
    "all_finite": bool(all(np.isfinite(x["theta_hat"]).all() and np.isfinite(x["chi2"]).all() for x in P.values() if x is not None))}
n200, n50 = want_n["K_zero"], want_n["K_a_g0_1"]
full = n200 == 200 and n50 == 50
L200, L50 = (0.30, 108, 163, 175, 200), (0.60, 20, 47, 39, 50)
mine = {}
for key, cfg in (("K_zero", "K"), ("S_zero", "S")):
    V = np.load(os.path.join(OUT, "parts", "config_%s.npz" % cfg))["V_tot"]
    d = np.sqrt(np.diag(V))
    pb = pulls(P[key]).mean(axis=0)
    val = float(P[key]["b"].size * pb @ np.linalg.solve(V / np.outer(d, d), pb))
    mine["0e_" + key] = {"value": val, "pass": bool(val <= 29.8)}
c1, merged = {}, []
for world, pars in (("K", PARS), ("S", ["kappa_g0", "d_g0"])):
    for p in pars:
        i = PARS.index(p)
        pl = np.concatenate([pulls(P["%s_%s_%d" % (world, p, k + 1)])[:, i] for k in range(4)])
        sg = np.concatenate([np.full(n50, np.sign(P["%s_%s_%d" % (world, p, k + 1)]["theta_star"][i])) for k in range(4)])
        row = three(pl, *L200)
        row["signed_mean"] = float(np.mean(sg * pl))
        row["pass"] = bool(row["pass"] and abs(row["signed_mean"]) <= 0.30)
        c1[world + "_" + p] = row
        if world == "K":
            merged.append(pl)
merged = np.concatenate(merged)
c1["merged"] = {"n": int(merged.size), "in1": int(np.sum(np.abs(merged) <= 1.0)),
                "pass": bool(merged.size == 2400 and 1541 <= np.sum(np.abs(merged) <= 1.0) <= 1734)}
mine["criterion_1"] = c1
mine["far_from_zero"] = {p: three(pulls(P["FAR_" + p])[:, PARS.index(p)], *L50) for p in PARS if P["FAR_" + p] is not None}
pz = pulls(P["Z_eps_g0_prior"])
mine["criterion_2"] = {p: three(pz[:, i], *L50) for i, p in enumerate(PARS)}
mine["criterion_3"] = {}
for kind in ("a", "kappa"):
    x = P["BEY_" + kind]
    pl = pulls(x)
    row = {"not_converged": int(np.sum(~x["converged"])), "recomputed": int(np.sum(x["recomputed"])), "n": int(pl.shape[0])}
    ok = row["not_converged"] <= 5 and row["n"] == 50
    for g in ("g0", "g1"):
        mean = float(pl[:, PARS.index(kind + "_" + g)].mean())
        row[kind + "_" + g] = {"mean_pull": mean, "pass": bool(abs(mean) <= 0.60)}
        ok = ok and abs(mean) <= 0.60
    row["pass"] = bool(ok)
    mine["criterion_3"][kind] = row
res["kernel_world_differences_from_the_verdict"] = same(mine, verdict["kernel_world"])
zero = np.array(fs["injections"]["zero"]["theta_hat"])
c4 = {}
for k, r in fs["injections"].items():
    if k == "zero":
        continue
    th, t, m = np.array(r["theta_hat"]), np.array(r["theta_star"]), np.array(r["m"])
    for i in np.flatnonzero(t != 0):
        dd = th[:, i] - zero[:, i]
        D, e = float(dd.mean()), float(dd.std(ddof=1) / np.sqrt(dd.size))
        judged = bool(0.10 * abs(t[i]) >= 3 * e)
        c4["%s:%s" % (k, PARS[i])] = {"D": D, "e": e, "judged": judged, "pass": bool((not judged) or abs(D - m[i]) <= 0.10 * abs(t[i]) + e)}
res["criterion_4_differences_from_the_verdict"] = same(c4, verdict["full_simulation"]["criterion_4"])
res["criterion_4_items"] = len(c4)
res["full_simulation_parts"] = {"ten_parts": bool(zero.shape == (10, 12)), "injections": len(fs["injections"])}
ref = np.concatenate([P["K_zero"]["chi2"]] + [P["K_%s_%d" % (p, i + 1)]["chi2"] for p in PARS for i in range(4)])
forms = {}
for k in "abcd":
    x = P["OOF_" + k]
    pv = (1.0 + np.array([np.sum(ref >= c) for c in x["chi2"]])) / (ref.size + 1.0)
    sh = (x["theta_hat"] / x["err"]).mean(axis=0)
    forms[k] = {"largest_mean_shift": float(np.max(np.abs(sh))), "median_p": float(np.median(pv)), "n_p_below_0p05": int(np.sum(pv < 0.05)),
                "not_passed": bool(np.max(np.abs(sh)) > 2.0 and np.median(pv) >= 0.05)}
res["forms_reference_set_all_2600_used"] = bool(oof["reference_set"]["all_used"])
res["forms_differences_from_the_verdict"] = same(forms, verdict["forms"]) if oof["reference_set"]["all_used"] else "not compared: the reference set was the zero-injection runs only"
v = {"0_e": mine["0e_K_zero"]["pass"], "0_e_small_sample": mine["0e_S_zero"]["pass"],
     "criterion_1": all(x["pass"] for k, x in c1.items() if k.startswith("K_") or k == "merged"),
     "small_sample": all(x["pass"] for k, x in c1.items() if k.startswith("S_")),
     "far_from_zero": all(x["pass"] for x in mine["far_from_zero"].values()),
     "criterion_2": all(x["pass"] for x in mine["criterion_2"].values()), "criterion_3": all(x["pass"] for x in mine["criterion_3"].values()),
     "criterion_4": all(x["pass"] for x in c4.values()), "forms": not any(x["not_passed"] for x in forms.values())}
res["verdict_items_recounted"] = {k: bool(x) for k, x in v.items()}
res["verdict_items_equal"] = bool(all(bool(x) == bool(verdict["verdict_items"][k]) for k, x in v.items()))
res["G3_passed_in_the_verdict"] = bool(verdict["G3_passed"])
res["full_numbers"] = bool(full)
res["totals"] = {"not_converged": int(sum(np.sum(~x["converged"]) for r, x in P.items() if x is not None and not r.startswith("OOF"))),
                 "recomputed": int(sum(np.sum(x["recomputed"]) for r, x in P.items() if x is not None and not r.startswith("OOF"))),
                 "in_the_verdict": verdict["totals"]}
res["all_good"] = bool(all(res["payload"].values()) and all(res["pseudo_experiments"][k] for k in res["pseudo_experiments"] if k != "total")
                       and not res["kernel_world_differences_from_the_verdict"] and not res["criterion_4_differences_from_the_verdict"]
                       and (not isinstance(res["forms_differences_from_the_verdict"], list) or not res["forms_differences_from_the_verdict"])
                       and res["verdict_items_equal"])
with io.open(os.path.join(HERE, "verify_%s.json" % os.path.basename(OUT)), "w", encoding="utf-8", newline="\n") as f:
    json.dump(res, f, indent=1, ensure_ascii=False)
for k, x in res.items():
    print(k, json.dumps(x, ensure_ascii=False)[:400])
