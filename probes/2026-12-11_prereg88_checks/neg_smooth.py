# -*- coding: utf-8 -*-
"""Probe 1A: Smooth efficiency shapes (slope, endcap) acting on mu- under 4-class charge rows + prior (C).

Label: probe; closed worlds only; no charge-signed real data read; single implementation.
Reuses probes/2026-12-10_charge_rows_four_classes/{qf_block.py, qf_data_z.npz} unmodified.
Outputs: probes/2026-12-11_prereg88_checks/neg_smooth[_smoke].json
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
from scipy import optimize, stats

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--nrep", type=int, default=3)
ARGS = ap.parse_args()
if ARGS.cpu:
    os.environ["QC_CPU"] = "1"
    os.environ["DP_CPU"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
ROOT = os.path.dirname(PROBES)
QF_DIR = os.path.join(PROBES, "2026-12-10_charge_rows_four_classes")
sys.path.insert(0, QF_DIR)
sys.path.insert(0, os.path.join(PROBES, "2026-12-10_solver_bookkeeping"))
sys.path.insert(0, os.path.join(PROBES, "2026-12-10_common_d_prior"))

import torch  # noqa: E402
import qf_block as QF  # noqa: E402
import sb_solve as SB  # noqa: E402
import dp_prior as DP  # noqa: E402

QB = QF.QB
VW, M, ND, S2, SP, G = QB.VW, QB.M, QB.ND, QB.S2, QB.VW.SP, QB.VW.G
assert DP.SP is SP, "two copies of sp_prior"
T64, NU, NG = QB.T64, QB.NU, S2.NG
SMOKE, TAG = M.SMOKE, M.TAG
SEED = 886000 if SMOKE else 20262401
DATA4 = os.path.join(QF_DIR, "qf_data_z%s.npz" % TAG)
JPATH = os.path.join(HERE, "neg_smooth%s.json" % TAG)

WORLDS = [
    ("KA_null", "neg_slope", 0.0, 0),
    ("neg_slope:0.0315", "neg_slope", 0.0315, 1 if SMOKE else ARGS.nrep),
    ("neg_slope:0.07", "neg_slope", 0.07, 1 if SMOKE else ARGS.nrep),
    ("neg_endcap:0.0315", "neg_endcap", 0.0315, 1 if SMOKE else ARGS.nrep),
    ("neg_endcap:0.07", "neg_endcap", 0.07, 1 if SMOKE else ARGS.nrep),
]


def n(t):
    return [float(v) for v in (t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)).reshape(-1)]


def load_thresholds():
    thresholds = {}
    qa_path = os.path.join(QF_DIR, "qf_alarm.json")
    if os.path.exists(qa_path):
        qa = json.load(open(qa_path, encoding="utf-8"))
        thresholds["sandbox_B"] = {"mu0": float(qa["null"]["mean"]), "sd": float(qa["null"]["sd_measured"]), "line": float(qa["null"]["line_B"])}
    v2_files = sorted(glob.glob(os.path.join(ROOT, "studies", "FGV1", "parts", "v2_b*.json")))
    if v2_files:
        xs = []
        for f in v2_files:
            xs.extend([float(c["X_charge"]) for c in json.load(open(f, encoding="utf-8"))["copies"]])
        a = np.array(xs, dtype=np.float64)
        mu = float(a.mean())
        sd = float(a.std(ddof=1))
        w = max(sd, float(np.sqrt(2.0 * mu)))
        thresholds["formal_V2"] = {"copies": int(a.size), "mu0": mu, "sd": sd, "sqrt_2_mean": float(np.sqrt(2.0 * mu)), "line": float(mu + 3.0 * w)}
    return thresholds


def p_above(mu0, nc, line):
    return float(stats.chi2.sf(line, mu0)) if nc <= 0 else float(stats.ncx2.sf(line, mu0, nc))


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    ND.KSS_Z = VW.KSS
    SB.install_gn(VW)
    SB.END_CHECK = True
    SB.RECORDS[:] = []

    out = {"label": "probe; smooth efficiency shapes on mu- under 4-class charge rows + prior (C); closed worlds", "smoke": SMOKE,
           "seed": SEED, "worlds": {}, "tests": {}, "predictions": {}}
    dump = lambda: json.dump(out, open(JPATH, "w", encoding="utf-8"), indent=1)

    maps = M.load_map()
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    k = VW.DA.model_kinematics(ND.NJ.RES["Z"]["cache"])
    chz.w = chz.w * T64(G.pair_pass(G.load_map(os.path.join(VW.GT, "gt_pass_map.npz")), k["ptp"], k["ep"], k["ptn"], k["en"]))
    for ch in (chz, chj):
        ch.mode = M.MAIN
        ch.set_split(True)
        ch.point(None)
    SP.install("wide")
    bz, bj = QF.BlockZShape("Z", chain=chz, var="_glob"), VW.BlockV("J", chain=chj, var="_rule")
    zj = [bz, bj]
    cb = QF.ChargeBlock4(chz, DATA4, cfg="main")
    P0 = S2.prior(ND.ELL)
    DP.LEVEL_FACTOR, DP.STEPS_OLD = 2.0, True
    P1 = DP.wide_d(ND.ELL)
    A = QB.readings33()
    zero = torch.zeros(NU, dtype=P0.dtype, device=P0.device)
    sd_prior = {lab: torch.sqrt(torch.diagonal(A @ torch.linalg.solve(P, A.T))) for lab, P in (("with", P1), ("without", P0))}
    out["rows"] = {"Z": [int(bz.nrow), int(bz.G)], "J": [int(bj.nrow), int(bj.G)], "charge": int(cb.nrow), "charge_per_class": cb.rows_per_class}
    out["prior_sd_of_the_common_d"] = {lab: float(sd_prior[lab][32]) for lab in sd_prior}
    log("init: Z %d/%d, J %d/%d, charge %d %s; prior_sd(d)=%.4e; dev=%s (%.1fs)"
        % (bz.nrow, bz.G, bj.nrow, bj.G, cb.nrow, cb.rows_per_class, out["prior_sd_of_the_common_d"]["with"], P0.device, time.time() - t0))

    def records():
        recs, SB.RECORDS[:] = list(SB.RECORDS), []
        ends = [r["end_point"]["full_step_in_posterior_errors"] for r in recs if "end_point" in r]
        return {"solves": len(recs), "iterations": [r["iterations_done"] for r in recs],
                "full_step_at_the_end_point_in_posterior_errors": ends,
                "largest_full_step_at_an_end_point": (max(ends) if ends else None),
                "solves_above_the_valve": int(sum(v > SB.VALVE for v in ends))}

    def solve_set(blocks, data, P, sd0, label, nrep, seed0):
        t1 = time.time()
        M.set_model(zj, M.MAIN, None)
        xa, _, _, n1, _ = VW.gn(blocks, data, P, zero)
        M.set_model(zj, M.MAIN, xa)
        x0, parts, pr, n2, step = VW.gn(blocks, data, P, xa)
        del xa
        H, jac = VW.normal(blocks, data, x0, P)
        del jac
        chol = torch.linalg.cholesky(H)
        del H
        sdp = torch.sqrt(torch.diagonal(A @ torch.cholesky_solve(A.T.contiguous(), chol)))
        del chol
        r = {"centre": n(A @ x0), "sd_post": n(sdp), "rho": n(sdp / sd0), "chi2": parts, "prior_term": pr, "iterations": [n1, n2], "last_step": step, "replicas": []}
        for kk in range(nrep):
            seed = seed0 + 10 * kk
            dk = [VW.add_noise(d, seed + i) for i, d in enumerate(data)]
            xk, pk, _, nk, _ = VW.gn(blocks, dk, P, x0)
            r["replicas"].append({"seed": seed, "reading": n(A @ xk), "chi2": pk, "iterations": nk})
            del xk, dk
        r["solver"] = records()
        log("   %-9s (%d+%d it) X=%.2f common_d=%+.4e+-%.3e valve_max=%.4f (%.0fs)"
            % (label, n1, n2, parts[2][0] if len(parts) > 2 else -1.0, r["centre"][32], r["sd_post"][32],
               r["solver"]["largest_full_step_at_an_end_point"] or 0.0, time.time() - t1))
        del x0
        torch.cuda.empty_cache()
        return r

    for idx, (wname, shape, amp, nrep) in enumerate(WORLDS):
        tw = time.time()
        log("world %s (shape=%s, amp=%g, nrep=%d)" % (wname, shape, amp, nrep))
        for B in zj:
            B.truth_x = zero
        bz.shape, bz.eff_amp = shape, amp
        M.set_model(zj, M.MAIN, zero)
        d0 = VW.clean_rows(zj, False)
        bz.eff_amp = 0.0
        cb.shape, cb.eff_amp = shape, amp
        dq = cb.pseudo(zero)
        cb.eff_amp = 0.0

        w = {"shape": shape, "amplitude": amp, "charge_rows": cb.nrow}
        w["with"] = solve_set(zj + [cb], d0 + [dq], P1, sd_prior["with"], "with", nrep, SEED + 1000 * idx)
        w["with"]["X_centre"] = float(w["with"]["chi2"][2][0])
        w["with"]["X_copies"] = [float(r["chi2"][2][0]) for r in w["with"]["replicas"]]
        if amp > 0.0:
            w["without"] = solve_set(zj, d0, P0, sd_prior["without"], "without", 0, 0)
            mv = (np.array(w["with"]["centre"][:24]) - np.array(w["without"]["centre"][:24])) / np.array(w["without"]["sd_post"][:24])
            w["largest_move_of_scale_K_L_against_without"] = float(np.abs(mv).max())
        out["worlds"][wname] = w
        dump()
        log("world %s done (%.0fs)" % (wname, time.time() - tw))

    # ------------------------------------------------------------------ Known Answers & Arithmetic Comparison
    kn = out["worlds"]["KA_null"]["with"]
    above_valve = sum(w["with"]["solver"]["solves_above_the_valve"] + (w.get("without", {}).get("solver", {}).get("solves_above_the_valve", 0)) for w in out["worlds"].values())
    out["tests"]["KA_null"] = {"common_d": kn["centre"][32], "X_centre": kn["X_centre"], "pass": bool(abs(kn["centre"][32]) < 1e-12 and kn["X_centre"] < 1e-12)}
    out["tests"]["KA_valve"] = {"solves_above_valve": int(above_valve), "pass": bool(above_valve == 0)}

    thresholds = load_thresholds()
    out["thresholds"] = thresholds
    out["comparison_vs_mu_plus"] = {}
    qa_path = os.path.join(QF_DIR, "qf_alarm.json")
    qa_shapes = json.load(open(qa_path, encoding="utf-8"))["shapes"] if os.path.exists(qa_path) else {}

    for neg_s, pos_s in (("neg_slope", "slope"), ("neg_endcap", "endcap")):
        ws = [out["worlds"]["%s:%s" % (neg_s, a)]["with"] for a in ("0.0315", "0.07")]
        amps = np.array([0.0315, 0.07], dtype=np.float64)
        Xs = np.array([w["X_centre"] for w in ws], dtype=np.float64)
        ds = np.array([w["centre"][32] for w in ws], dtype=np.float64)
        pc, pd = np.polyfit(amps, Xs / amps ** 2, 1), np.polyfit(amps, ds / amps, 1)
        X_of = lambda q, p=pc: float(q * q * np.polyval(p, q))
        d_of = lambda q, p=pd: float(q * np.polyval(p, q))

        det = {}
        for tname, th in thresholds.items():
            mu0, line = th["mu0"], th["line"]
            hi = 6.0 * amps[-1]
            if p_above(mu0, X_of(hi), line) < 0.9:
                det[tname] = None
            else:
                q90 = float(optimize.brentq(lambda v: p_above(mu0, X_of(v), line) - 0.9, 1e-4 * amps[0], hi))
                det[tname] = {"amplitude": q90, "faked_common_d": d_of(q90), "abs_faked_d": abs(d_of(q90)), "X_at_centre": X_of(q90),
                              "copies_above_line": {str(a): int(sum(x > line for x in out["worlds"]["%s:%s" % (neg_s, a)]["with"]["X_copies"])) for a in ("0.0315", "0.07")}}

        comp = {"measured": [{"amplitude": float(a), "faked_common_d": float(d), "X_centre": float(x),
                              "largest_move_KL": out["worlds"]["%s:%s" % (neg_s, str(a))]["largest_move_of_scale_K_L_against_without"]}
                             for a, d, x in zip(amps, ds, Xs)],
                "at_detection_0p9": det}
        if pos_s in qa_shapes:
            pos_meas = qa_shapes[pos_s]["measured"]
            pos_b09 = abs(qa_shapes[pos_s]["at_detection"]["B_0.9"]["faked_common_d"])
            comp["mu_plus_ref"] = {"measured": [{"amplitude": m["amplitude"], "faked_common_d": m["faked_common_d"], "X_centre": m["X_at_the_centre"]} for m in pos_meas],
                                   "sandbox_B_0p9_abs_d": pos_b09}
            comp["rel_abs_d_vs_mu_plus"] = [float(abs(ds[i]) / abs(pos_meas[i]["faked_common_d"]) - 1.0) for i in range(2)]
            comp["rel_X_vs_mu_plus"] = [float(Xs[i] / pos_meas[i]["X_at_the_centre"] - 1.0) for i in range(2)]
            if det.get("sandbox_B"):
                comp["rel_0p9_abs_d_vs_mu_plus_sandbox"] = float(det["sandbox_B"]["abs_faked_d"] / pos_b09 - 1.0)
        out["comparison_vs_mu_plus"][neg_s] = comp

    if not SMOKE:
        c_sl, c_ec = out["comparison_vs_mu_plus"]["neg_slope"], out["comparison_vs_mu_plus"]["neg_endcap"]
        pm1 = (all(m["faked_common_d"] < 0 for c in (c_sl, c_ec) for m in c["measured"])
               and all(abs(r) < 0.05 for c in (c_sl, c_ec) for r in c["rel_abs_d_vs_mu_plus"]))
        pm2 = (all(abs(r) < 0.10 for c in (c_sl, c_ec) for r in c["rel_X_vs_mu_plus"])
               and all(abs(c["rel_0p9_abs_d_vs_mu_plus_sandbox"]) < 0.05 and c["at_detection_0p9"]["formal_V2"]["abs_faked_d"] < 1e-3 for c in (c_sl, c_ec)))
        th_key = "formal_V2" if "formal_V2" in thresholds else "sandbox_B"
        pm3 = (all(c["at_detection_0p9"][th_key]["copies_above_line"]["0.07"] == 3 for c in (c_sl, c_ec))
               and all(m["largest_move_KL"] < 0.45 for c in (c_sl, c_ec) for m in c["measured"]))
        out["predictions"] = {"PM1": {"hit": bool(pm1)}, "PM2": {"hit": bool(pm2)}, "PM3": {"hit": bool(pm3)}}

    out["wall_s"] = time.time() - t0
    dump()
    log("tests: " + json.dumps(out["tests"]))
    if out["predictions"]:
        log("predictions: " + json.dumps(out["predictions"]))
    log("done in %.0fs" % out["wall_s"])


if __name__ == "__main__":
    main()
