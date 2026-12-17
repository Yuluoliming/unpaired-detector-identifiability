# -*- coding: utf-8 -*-
"""The main configuration solved at the correlation lengths next to the one in use: how far the 216 readings move.
PROBE; GPU; all data, all model pairs; data readings are not results.  My check (Fable), no second implementation.

Why.  Section 9 of the candidate text has a row "correlation length of the smoothness prior" without a number.  The
length is chosen on held-out rows from a grid with steps of sqrt(2) (cl_select.py); in the closed world of 2026-12-03
a five-fold rotation chose the same grid point in 91 of 100 repetitions and a neighbouring one otherwise.  So one grid
step is an upper bound of "one error" of this input.  This script solves the main configuration (window 2 sigma68,
rule on, same-sign factor 1.75, pass weight on; mass rows only, as stored on 2026-12-09) at 0.25 and at its two
neighbours, and at the length chosen by cl_select.json if that is another one, and reports the moves of the readings
in units of the posterior error at the reference length.

Known answer (written before running)
  KN1  at 0.25 the 216 readings equal those of the stored main solve (sb_fields.npz, main_n2p0) within 1e-6 posterior
       errors.
Predictions (written 2026-12-10 before running; probabilities)
  PN1 (0.7)  between 0.25 and each neighbour the 24 eta readings (scale, K, L) move by less than 0.5 posterior errors.
  PN2 (0.6)  the largest move among the 192 cell means of E and O is below 1.0 posterior errors for each neighbour.
  PN3 (0.6)  the mean of the eight scale readings moves by less than 0.3 of the posterior error of one scale reading.

usage: [NC_SMOKE=1] [CN_CPU=1] [CN_ELLS=0.353553,0.25,0.176777] python -B cl_neighbours.py -> cl_neighbours<_smoke>.json, cl_neighbours_fields<_smoke>.npz
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
GT = os.path.join(PROBES, "2026-12-09_global_track_rule")
SBD = os.path.join(PROBES, "2026-12-10_solver_bookkeeping")
if os.environ.get("CN_CPU") == "1":                       # wiring checks on the CPU while the GPU is busy (the trick of qc_block.py)
    _dev = torch.device
    torch.device = lambda *a, **k: _dev("cpu") if (a and a[0] == "cuda") else _dev(*a, **k)
sys.path.insert(0, GT)
sys.path.insert(0, SBD)
sys.path.insert(0, os.path.join(PROBES, "2026-12-09_field_validation_sandbox"))
import gt_run as GR  # noqa: E402
import sb_solve as SB  # noqa: E402
import vp_worlds as VW  # noqa: E402

M, FF, ND, SP, G = GR.M, GR.FF, GR.ND, GR.SP, GR.G
S2, DA = ND.S2, FF.DA
T64, SMOKE, TAG, ITERS = GR.T64, GR.SMOKE, GR.TAG, GR.ITERS
WI, KSS = 2, GR.KSS_RULE
GROUPS = VW.GROUPS
REF = 0.25
near = lambda a, b: abs(a - b) < 1e-6 * max(abs(a), abs(b))


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    ells = [float(v) for v in os.environ["CN_ELLS"].split(",")] if os.environ.get("CN_ELLS") else [REF * math.sqrt(2.0), REF, REF / math.sqrt(2.0)]
    cpath = os.path.join(HERE, "cl_select%s.json" % TAG)
    chosen = None
    if os.path.exists(cpath):
        chosen = json.load(open(cpath, encoding="utf-8")).get("choice", {}).get("ell")
        if chosen is not None and not any(near(chosen, e) for e in ells):
            ells += [chosen * math.sqrt(2.0), chosen, chosen / math.sqrt(2.0)]
            ells = [e for i, e in enumerate(ells) if not any(near(e, f) for f in ells[:i])]
    out = {"label": "probe; the main configuration at neighbouring correlation lengths; data readings are not results", "smoke": SMOKE, "reference": REF,
           "chosen_by_cl_select": chosen, "window": ND.WNAME[WI], "same_sign_factor": KSS, "runs": {}, "tests": {}}
    jpath, fpath = os.path.join(HERE, "cl_neighbours%s.json" % TAG), os.path.join(HERE, "cl_neighbours_fields%s.npz" % TAG)
    dump = lambda: json.dump(out, open(jpath, "w", encoding="utf-8"), indent=1)

    maps = M.load_map()
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    chains = (chz, chj)
    k = DA.model_kinematics(ND.NJ.RES["Z"]["cache"])
    chz.w = chz.w * T64(G.pair_pass(G.load_map(os.path.join(GT, "gt_pass_map.npz")), k["ptp"], k["ep"], k["ptn"], k["en"]))
    SP.install("wide")
    SB.install(S2)
    A = SB.readings216()
    fields = {}

    def two_pass(ell):
        for ch in chains:
            ch.mode = M.MAIN
            ch.set_split(True)
            ch.point(None)
        x1, rec = None, {}
        for p in (1, 2):
            if p == 2:
                for ch in chains:
                    ch.point(x1)
            blocks = [ND.BlockD("Z", chain=chz, var="_glob"), ND.BlockD("J", chain=chj, var="_rule")]
            data = [blocks[0].data(WI, kss=KSS), blocks[1].data(WI)]
            x, parts, pr, H, P, n = SB.solve(blocks, data, ell, iters=ITERS)
            s = SB.RECORDS.pop()
            rec["pass_%d" % p] = {"iterations": n, "stopped_on_the_stop_line": s["stopped_on_the_stop_line"], "chi2": parts, "prior_term": pr,
                                  "five_failed_before_the_last_iteration": bool(any(i["all_five_trials_failed"] for i in s["iterations"][:-1])),
                                  "full_step_at_the_end_point_in_posterior_errors": s["end_point"]["full_step_in_posterior_errors"]}
            if p == 1:
                x1 = x
                del H, P
            del blocks, data
            torch.cuda.empty_cache()
        chol = torch.linalg.cholesky(H)
        X = torch.cholesky_solve(A.T.contiguous(), chol)
        sd = torch.sqrt(torch.diagonal(A @ X))
        est = A @ x
        del H, P, chol, X
        torch.cuda.empty_cache()
        return x, est.cpu().numpy(), sd.cpu().numpy(), rec

    for ell in ells:
        x, est, sd, rec = two_pass(ell)
        name = "%.6g" % ell
        rec.update({"ell": ell, "est": [float(v) for v in est], "sd": [float(v) for v in sd]})
        out["runs"][name] = rec
        fields["ell_" + name.replace(".", "p")] = x.cpu().numpy()
        del x
        log("ell %-8.4g iterations %d + %d ; chi2 Z %s J/psi %s ; prior term %.1f ; end-point step %.4f ; mean scale %.4fe-3, K inner four %.4f, mean L %+.2f MeV   (%.0f s)"
            % (ell, rec["pass_1"]["iterations"], rec["pass_2"]["iterations"], " ".join("%.1f" % v for v in rec["pass_2"]["chi2"][0]),
               " ".join("%.1f" % v for v in rec["pass_2"]["chi2"][1]), rec["pass_2"]["prior_term"], rec["pass_2"]["full_step_at_the_end_point_in_posterior_errors"],
               1e3 * est[0:8].mean(), est[10:14].mean(), 1e3 * est[16:24].mean(), time.time() - t0))
        dump()
        np.savez(fpath, **fields)

    T, Rn = out["tests"], out["runs"]
    rk = "%.6g" % REF
    if rk in Rn:
        e0, s0 = np.array(Rn[rk]["est"]), np.array(Rn[rk]["sd"])
        spath = os.path.join(SBD, "sb_fields%s.npz" % TAG)
        if os.path.exists(spath):
            xs = T64(np.load(spath)["main_n2p0"])
            d = float(np.max(np.abs(e0 - (A @ xs).cpu().numpy()) / s0))
            T["KN1"] = {"largest_difference_in_posterior_errors": d, "pass": bool(d < 1e-6)}
            log("KN1: ell 0.25 against the stored main solve: %.2e posterior errors -> %s" % (d, T["KN1"]["pass"]))
        out["moves_against_the_reference"] = {}
        for name, r in Rn.items():
            if name == rk:
                continue
            mv = (np.array(r["est"]) - e0) / s0
            out["moves_against_the_reference"][name] = {
                "largest_by_group": {g: float(np.max(np.abs(mv[a:b]))) for g, (a, b) in GROUPS.items()},
                "rms_by_group": {g: float(np.sqrt(np.mean(mv[a:b] ** 2))) for g, (a, b) in GROUPS.items()},
                "mean_scale_in_units_of_one_scale_error": float((np.array(r["est"])[0:8].mean() - e0[0:8].mean()) / s0[0:8].mean()),
                "mean_scale_1e-3": [float(1e3 * e0[0:8].mean()), float(1e3 * np.array(r["est"])[0:8].mean())],
                "K_inner_four": [float(e0[10:14].mean()), float(np.array(r["est"])[10:14].mean())],
                "mean_L_MeV": [float(1e3 * e0[16:24].mean()), float(1e3 * np.array(r["est"])[16:24].mean())],
                "posterior_error_ratio_by_group": {g: float(np.median(np.array(r["sd"])[a:b] / s0[a:b])) for g, (a, b) in GROUPS.items()}}
            log("ell %s against %s: largest move by group %s ; rms %s" % (name, rk, json.dumps({g: round(v, 3) for g, v in out["moves_against_the_reference"][name]["largest_by_group"].items()}),
                                                                         json.dumps({g: round(v, 3) for g, v in out["moves_against_the_reference"][name]["rms_by_group"].items()})))
        nb = [n for n in Rn if n != rk and (near(float(n), REF * math.sqrt(2.0)) or near(float(n), REF / math.sqrt(2.0)) or abs(float(n) / REF - math.sqrt(2.0)) < 1e-4
                                            or abs(float(n) * math.sqrt(2.0) / REF - 1.0) < 1e-4)]
        if len(nb) == 2 and not SMOKE:
            mo = out["moves_against_the_reference"]
            eta = {n: max(mo[n]["largest_by_group"][g] for g in ("scale", "K", "L")) for n in nb}
            T["PN1"] = {"largest_move_of_scale_K_L": eta, "hit": bool(all(v < 0.5 for v in eta.values()))}
            eo = {n: max(mo[n]["largest_by_group"][g] for g in ("E", "O")) for n in nb}
            T["PN2"] = {"largest_move_of_E_O_cell_means": eo, "hit": bool(all(v < 1.0 for v in eo.values()))}
            ms = {n: mo[n]["mean_scale_in_units_of_one_scale_error"] for n in nb}
            T["PN3"] = {"mean_scale_move": ms, "hit": bool(all(abs(v) < 0.3 for v in ms.values()))}
    out["wall_s"] = time.time() - t0
    dump()
    log("tests: " + json.dumps(T))
    log("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
