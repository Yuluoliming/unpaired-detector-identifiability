# -*- coding: utf-8 -*-
"""The main configuration on data (mass rows only, as stored) solved under the two proposed priors of the phi-average
of O: how far do the readings move?  PROBE; GPU; all data, all model pairs; data readings are not results.
My check (Fable), no second implementation.  The priors are proposals (dp_prior.py); nothing is adopted here.

No charge row of the data is read: the solve is the stored one (Z and J/psi mass rows), only the prior changes.
What it does read that was not read before: the common d that the MASS rows alone give on data when the prior lets
it go (posterior error about 0.9e-3 under A and 1.45e-3 under B, 8 to 13 times worse than the charge rows would
give).  The twelve-parameter fits have shown d on data to 2e-4 since 2026-12-04, so this reveals nothing new about
the size of d.

Variants: "present" (sp_prior.wide, the prior of section 8.3), "A" (level 2e-3 / 2e-2 per eta bin), "B" (4e-3 / 4e-2).

Known answer (written before running)
  KX1  "present" reproduces the stored main solve (sb_fields.npz, main_n2p0): the 216 readings within 1e-6 posterior
       errors.
Predictions (written 2026-12-10 before running; probabilities; moves in units of the present posterior errors)
  PX1 (0.7)  the 24 readings of scale, K and L move by less than 0.1 under A and under B.
  PX2 (0.6)  the 96 cell means of E move by less than 0.3.
  PX3 (0.6)  the 96 cell means of O, after subtracting their common mean, move by less than 0.5.
  PX4 (0.6)  the common d that the mass rows give is within 2 of its own posterior errors of zero under A and B.
  PX5 (0.7)  each of the six chi2 blocks changes by less than 1.0.

Variant "C" (added 2026-12-10, after the smoke of A and B on the small pools and while their full run was still
going; the smoke had shown K moving by 1.9 and the Z phi rows' chi2 dropping by 13 under A and B, which loosen the
STEPS between fine eta rows of the phi-average of O by 10 to 25 times together with the level).  C takes the levels
of B (4e-3 / 4e-2 per eta bin) and leaves the steps at their present widths (dp_prior.py, variant "_x2lev"): the
smallest change that gives a constant common to all of O the width 1.99e-3.
Predictions for C (written before C was run on anything but dp_prior.py's matrix checks; same units)
  PY1 (0.7)  the 24 readings of scale, K and L move by less than 0.1.
  PY2 (0.7)  the 96 cell means of E move by less than 0.1.
  PY3 (0.6)  the 96 cell means of O, after subtracting their common mean, move by less than 0.3.
  PY4 (0.6)  the common d that the mass rows give is within 2 of its own posterior errors of zero, and that
             posterior error is between 1.0e-3 and 1.6e-3.
  PY5 (0.6)  each of the six chi2 blocks changes by less than 1.0.

How much of a drop of chi2 is noise?  (added with C, after the full run had shown the six chi2 blocks dropping by
31.7 in all under A.)  For a linear model with Gaussian noise and a truth that the prior does not bias, the
expected chi2 of the rows at the solution is  rows - unknowns + tr((H^-1 P)^2)  (H = J^T W J + P the matrix whose
inverse is the posterior, P the prior).  So between two priors the drop that fitting noise alone would give is the
difference of tr((H^-1 P)^2); a larger observed drop says the tighter prior was holding down structure the rows
ask for.  Each run stores tr(H^-1 P) and tr((H^-1 P)^2).  Written before any of these traces was computed:
  PT1 (0.6)  the noise-only drop between the present prior and B is between 5 and 20 (the observed one under A
             is 31.7).
  PT2 (0.7)  between the present prior and C it is below 2.

usage: [NC_SMOKE=1] [DD_VARIANTS=present,A,B | C | ...] python -B dp_data.py
       -> dp_data<_VARIANTS><_smoke>.json, dp_data_fields<_VARIANTS><_smoke>.npz   (no suffix for the default list;
       without "present" in the list the reference is read from the default run's file)
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
GT = os.path.join(PROBES, "2026-12-09_global_track_rule")
SBD = os.path.join(PROBES, "2026-12-10_solver_bookkeeping")
sys.path.insert(0, GT)
sys.path.insert(0, SBD)
sys.path.insert(0, os.path.join(PROBES, "2026-12-09_field_validation_sandbox"))
sys.path.insert(0, HERE)
import gt_run as GR  # noqa: E402
import sb_solve as SB  # noqa: E402
import vp_worlds as VW  # noqa: E402
import dp_prior as DP  # noqa: E402

M, FF, ND, SP, G = GR.M, GR.FF, GR.ND, GR.SP, GR.G
S2, DA = ND.S2, FF.DA
assert DP.S2 is S2 and DP.SP is SP, "dp_prior and gt_run must share ns_step2 and sp_prior"
T64, SMOKE, TAG, ITERS = GR.T64, GR.SMOKE, GR.TAG, GR.ITERS
WI, KSS, ELL = 2, GR.KSS_RULE, 0.25
GROUPS = VW.GROUPS
NG = S2.NG


SPEC = {"A": (1.0, False), "B": (2.0, False), "C": (2.0, True)}      # level factor ; steps between fine rows kept at their present widths
VARS = [v for v in os.environ.get("DD_VARIANTS", "present,A,B").split(",") if v]
SUF = "" if VARS == ["present", "A", "B"] else "_" + "".join(v for v in VARS if v != "present")


def set_prior(name):
    SP.install("wide")
    DP.LEVEL_FACTOR, DP.STEPS_OLD = 1.0, False
    if name == "present":
        return
    DP.LEVEL_FACTOR, DP.STEPS_OLD = SPEC[name]
    S2.prior = DP.wide_d


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    out = {"label": "probe; the main configuration on data under the proposed priors of the phi-average of O; data readings are not results", "smoke": SMOKE,
           "ell": ELL, "window": ND.WNAME[WI], "same_sign_factor": KSS, "runs": {}, "tests": {}}
    jpath, fpath = os.path.join(HERE, "dp_data%s%s.json" % (SUF, TAG)), os.path.join(HERE, "dp_data_fields%s%s.npz" % (SUF, TAG))
    out["variants"] = VARS
    maps = M.load_map()
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    chains = (chz, chj)
    k = DA.model_kinematics(ND.NJ.RES["Z"]["cache"])
    chz.w = chz.w * T64(G.pair_pass(G.load_map(os.path.join(GT, "gt_pass_map.npz")), k["ptp"], k["ep"], k["ptn"], k["en"]))
    SP.install("wide")
    SB.install(S2)
    A = SB.readings216()
    F = SP.functionals()                                        # 48 rows: [8:16] phi-mean of O per eta bin, [32] the common d
    fields = {}

    def two_pass():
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
            x, parts, pr, H, P, n = SB.solve(blocks, data, ELL, iters=ITERS)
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
        X = torch.cholesky_solve(P, chol)                       # H^-1 P
        t1 = float(torch.trace(X))
        t2 = float(sum((X[i:i + 1024] * X[:, i:i + 1024].T).sum() for i in range(0, X.shape[0], 1024)))
        rec["traces"] = {"unknowns": int(X.shape[0]), "tr_HinvP": t1, "tr_HinvP_squared": t2, "effective_parameters": X.shape[0] - t1}
        del X
        torch.cuda.empty_cache()
        res = {}
        for nm, B in (("216", A), ("48", F)):
            X = torch.cholesky_solve(B.T.contiguous(), chol)
            res[nm] = ((B @ x).cpu().numpy(), torch.sqrt(torch.diagonal(B @ X)).cpu().numpy())
            del X
        del H, P, chol
        torch.cuda.empty_cache()
        return x, res, rec

    for name in VARS:
        set_prior(name)
        x, res, rec = two_pass()
        rec.update({"est": [float(v) for v in res["216"][0]], "sd": [float(v) for v in res["216"][1]],
                    "est48": [float(v) for v in res["48"][0]], "sd48": [float(v) for v in res["48"][1]]})
        out["runs"][name] = rec
        fields[name] = x.cpu().numpy()
        del x
        e48, s48 = res["48"]
        log("%-8s effective parameters %.1f of %d ; tr((H^-1 P)^2) %.2f" % (name, rec["traces"]["effective_parameters"], rec["traces"]["unknowns"], rec["traces"]["tr_HinvP_squared"]))
        log("%-8s iterations %d + %d ; chi2 Z %s J/psi %s ; prior term %.1f ; end-point step %.4f ; common scale %.4fe-3 ; common d from the mass rows %+.3e +- %.3e   (%.0f s)"
            % (name, rec["pass_1"]["iterations"], rec["pass_2"]["iterations"], " ".join("%.1f" % v for v in rec["pass_2"]["chi2"][0]),
               " ".join("%.1f" % v for v in rec["pass_2"]["chi2"][1]), rec["pass_2"]["prior_term"], rec["pass_2"]["full_step_at_the_end_point_in_posterior_errors"],
               1e3 * e48[40], e48[32], s48[32], time.time() - t0))
        json.dump(out, open(jpath, "w", encoding="utf-8"), indent=1)
        np.savez(fpath, **fields)
    set_prior("present")

    T, R = out["tests"], dict(out["runs"])
    here = "present" in R
    if not here:                                               # the reference of the default run (same pools, same code path)
        rpath = os.path.join(HERE, "dp_data%s.json" % TAG)
        R["present"] = json.load(open(rpath, encoding="utf-8"))["runs"]["present"]
        out["present_read_from"] = os.path.basename(rpath)
    e0, s0 = np.array(R["present"]["est"]), np.array(R["present"]["sd"])
    spath = os.path.join(SBD, "sb_fields%s.npz" % TAG)
    if here and os.path.exists(spath):
        xs = T64(np.load(spath)["main_n2p0"])
        d = float(np.max(np.abs(e0 - (A @ xs).cpu().numpy()) / s0))
        T["KX1"] = {"largest_difference_in_posterior_errors": d, "pass": bool(d < 1e-6)}
        log("KX1: 'present' against the stored main solve: %.2e posterior errors -> %s" % (d, T["KX1"]["pass"]))
    c0 = np.array(R["present"]["pass_2"]["chi2"], dtype=float).ravel()
    out["moves_against_present"] = {}
    for name in [v for v in VARS if v != "present"]:
        r = R[name]
        e, s = np.array(r["est"]), np.array(r["sd"])
        mv = (e - e0) / s0
        a, b = GROUPS["O"]
        mo = ((e[a:b] - e[a:b].mean()) - (e0[a:b] - e0[a:b].mean())) / s0[a:b]
        e48, s48, p48, q48 = np.array(r["est48"]), np.array(r["sd48"]), np.array(R["present"]["est48"]), np.array(R["present"]["sd48"])
        dc = np.array(r["pass_2"]["chi2"], dtype=float).ravel() - c0
        out["moves_against_present"][name] = {
            "largest_by_group": {g: float(np.max(np.abs(mv[u:v]))) for g, (u, v) in GROUPS.items()},
            "rms_by_group": {g: float(np.sqrt(np.mean(mv[u:v] ** 2))) for g, (u, v) in GROUPS.items()},
            "O_cell_means_minus_their_common_mean": {"largest": float(np.max(np.abs(mo))), "rms": float(np.sqrt(np.mean(mo ** 2)))},
            "posterior_error_ratio_by_group": {g: float(np.median(s[u:v] / s0[u:v])) for g, (u, v) in GROUPS.items()},
            "common_d": {"present": float(p48[32]), "present_sd": float(q48[32]), "new": float(e48[32]), "new_sd": float(s48[32]), "new_in_its_posterior_errors": float(e48[32] / s48[32])},
            "phi_mean_of_O_per_eta_bin": {"present": [float(v) for v in p48[8:16]], "new": [float(v) for v in e48[8:16]], "new_sd": [float(v) for v in s48[8:16]]},
            "differences_of_neighbouring_bins": {"present": [float(v) for v in p48[33:40]], "new": [float(v) for v in e48[33:40]], "present_sd": [float(v) for v in q48[33:40]], "new_sd": [float(v) for v in s48[33:40]]},
            "common_scale_1e-3": [float(1e3 * p48[40]), float(1e3 * e48[40])], "K_inner_four": [float(e0[10:14].mean()), float(e[10:14].mean())],
            "mean_L_MeV": [float(1e3 * e0[16:24].mean()), float(1e3 * e[16:24].mean())], "chi2_blocks_minus_present": [float(v) for v in dc]}
        if "traces" in r and "traces" in R["present"]:
            out["moves_against_present"][name]["drop_of_chi2"] = {"observed": float(-dc.sum()), "noise_only": float(R["present"]["traces"]["tr_HinvP_squared"] - r["traces"]["tr_HinvP_squared"]),
                                                                  "effective_parameters_gained": float(r["traces"]["effective_parameters"] - R["present"]["traces"]["effective_parameters"])}
        m = out["moves_against_present"][name]
        log("%s against present: largest move by group %s ; O minus its common mean %.3f ; common d %+.3e +- %.3e (present %+.3e +- %.3e) ; chi2 blocks %s"
            % (name, json.dumps({g: round(v, 3) for g, v in m["largest_by_group"].items()}), m["O_cell_means_minus_their_common_mean"]["largest"],
               e48[32], s48[32], p48[32], q48[32], " ".join("%+.2f" % v for v in dc)))
    for name, m in out["moves_against_present"].items():
        if "drop_of_chi2" in m:
            log("%s: the six chi2 blocks drop by %.1f ; fitting noise alone would give %.1f (effective parameters gained %.1f)"
                % (name, m["drop_of_chi2"]["observed"], m["drop_of_chi2"]["noise_only"], m["drop_of_chi2"]["effective_parameters_gained"]))
    mo_ = out["moves_against_present"]
    if not SMOKE and "B" in mo_ and "drop_of_chi2" in mo_["B"]:
        v = mo_["B"]["drop_of_chi2"]["noise_only"]
        T["PT1"] = {"noise_only_drop": v, "hit": bool(5.0 < v < 20.0)}
    if not SMOKE and "C" in mo_ and "drop_of_chi2" in mo_["C"]:
        v = mo_["C"]["drop_of_chi2"]["noise_only"]
        T["PT2"] = {"noise_only_drop": v, "hit": bool(v < 2.0)}
    if not SMOKE and "C" in out["moves_against_present"]:
        m = out["moves_against_present"]["C"]
        v = max(m["largest_by_group"][g] for g in ("scale", "K", "L"))
        T["PY1"] = {"largest": v, "hit": bool(v < 0.1)}
        T["PY2"] = {"largest": m["largest_by_group"]["E"], "hit": bool(m["largest_by_group"]["E"] < 0.1)}
        v = m["O_cell_means_minus_their_common_mean"]["largest"]
        T["PY3"] = {"largest": v, "hit": bool(v < 0.3)}
        z, sd = m["common_d"]["new_in_its_posterior_errors"], m["common_d"]["new_sd"]
        T["PY4"] = {"in_posterior_errors": z, "posterior_error": sd, "hit": bool(abs(z) < 2.0 and 1.0e-3 < sd < 1.6e-3)}
        v = float(np.max(np.abs(m["chi2_blocks_minus_present"])))
        T["PY5"] = {"largest": v, "hit": bool(v < 1.0)}
    if not SMOKE and all(n in out["moves_against_present"] for n in ("A", "B")):
        mo = {n: out["moves_against_present"][n] for n in ("A", "B")}
        T["PX1"] = {"largest": {n: max(mo[n]["largest_by_group"][g] for g in ("scale", "K", "L")) for n in mo}}
        T["PX1"]["hit"] = bool(all(v < 0.1 for v in T["PX1"]["largest"].values()))
        T["PX2"] = {"largest": {n: mo[n]["largest_by_group"]["E"] for n in mo}}
        T["PX2"]["hit"] = bool(all(v < 0.3 for v in T["PX2"]["largest"].values()))
        T["PX3"] = {"largest": {n: mo[n]["O_cell_means_minus_their_common_mean"]["largest"] for n in mo}}
        T["PX3"]["hit"] = bool(all(v < 0.5 for v in T["PX3"]["largest"].values()))
        T["PX4"] = {"in_posterior_errors": {n: mo[n]["common_d"]["new_in_its_posterior_errors"] for n in mo}}
        T["PX4"]["hit"] = bool(all(abs(v) < 2.0 for v in T["PX4"]["in_posterior_errors"].values()))
        T["PX5"] = {"largest": {n: float(np.max(np.abs(mo[n]["chi2_blocks_minus_present"]))) for n in mo}}
        T["PX5"]["hit"] = bool(all(v < 1.0 for v in T["PX5"]["largest"].values()))
    out["wall_s"] = time.time() - t0
    json.dump(out, open(jpath, "w", encoding="utf-8"), indent=1)
    log("tests: " + json.dumps(T))
    log("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
