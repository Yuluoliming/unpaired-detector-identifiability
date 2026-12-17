# -*- coding: utf-8 -*-
"""Probe 1B: Correlation length choice under 4-class charge rows + prior (C) (closed world).

Label: probe; closed worlds only; no charge-signed real data read; single implementation.
Tests whether 4-class charge rows + prior (C) tilt the mass-row correlation length choice away from 0.25,
and checks how common d shifts across ell in [0.354, 0.25, 0.177] at the noise-free closed-world centre.
Outputs: probes/2026-12-11_prereg88_checks/cl_charge_C_b4[_smoke].json
"""
import argparse
import gc
import json
import math
import os
import sys
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--cpu", action="store_true")
ARGS = ap.parse_args()
if ARGS.cpu:
    os.environ["QC_CPU"] = "1"
    os.environ["DP_CPU"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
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
T64, NU = QB.T64, QB.NU
SMOKE, TAG = M.SMOKE, M.TAG
GRID = [0.5 / math.sqrt(2.0) ** k for k in range(5)]
ELLS = GRID[2:4] if SMOKE else GRID
ELL_NEIGH = [GRID[2], GRID[3]] if SMOKE else [GRID[1], GRID[2], GRID[3]]
NCOPY = 1 if SMOKE else 2
SEED = 887000 if SMOKE else 20262501
DATA4 = os.path.join(QF_DIR, "qf_data_z%s.npz" % TAG)
JPATH = os.path.join(HERE, "cl_charge_C_b4%s.json" % TAG)
key = lambda e: "%.6g" % e


def n(t):
    return [float(v) for v in (t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)).reshape(-1)]


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    ND.KSS_Z = VW.KSS
    SB.install_gn(VW)
    SB.END_CHECK = True
    SB.RECORDS[:] = []

    out = {"label": "probe; closed world; 4-class charge rows + prior (C) correlation length check", "smoke": SMOKE,
           "ells": ELLS, "copies": NCOPY, "seed": SEED, "scan": {}, "centre_neighbours": {}, "tests": {}, "predictions": {}}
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
    DP.LEVEL_FACTOR, DP.STEPS_OLD = 2.0, True

    bz, bj = QF.BlockZShape("Z", chain=chz, var="_glob"), VW.BlockV("J", chain=chj, var="_rule")
    zj = [bz, bj]
    cb = QF.ChargeBlock4(chz, DATA4, cfg="main")
    A = QB.readings33()
    truth = T64(np.load(os.path.join(VW.GT, "gt_fields%s.npz" % TAG))["main_n2p0"])
    for B in zj:
        B.truth_x = truth
    M.set_model(zj, M.MAIN, truth)
    d0 = VW.clean_rows(zj, False)
    dq = cb.pseudo(truth)

    P0_025 = S2.prior(0.25)
    PC_025 = DP.wide_d(0.25)
    sd_prior_d_C = float(torch.sqrt(torch.diagonal(A @ torch.linalg.solve(PC_025, A.T)))[32])
    zero = torch.zeros(NU, dtype=P0_025.dtype, device=P0_025.device)
    del P0_025
    gc.collect()
    torch.cuda.empty_cache()

    M.set_model(zj, M.MAIN, None)
    xa = VW.gn(zj + [cb], d0 + [dq], PC_025, zero)[0]
    M.set_model(zj, M.MAIN, xa)  # fixed rows at pass-1 centre (same shortcut as cl_charge.py)
    x0 = VW.gn(zj + [cb], d0 + [dq], PC_025, xa)[0]
    del xa, PC_025
    gc.collect()
    torch.cuda.empty_cache()
    SB.RECORDS[:] = []
    out["rows"] = {"Z": [int(bz.nrow), int(bz.G)], "J": [int(bj.nrow), int(bj.G)], "charge": int(cb.nrow), "charge_per_class": cb.rows_per_class}
    out["prior_sd_common_d_C_0p25"] = sd_prior_d_C
    log("centre ready; charge=%d %s; prior_sd(d)=%.4e (%.1fs)" % (cb.nrow, cb.rows_per_class, sd_prior_d_C, time.time() - t0))

    # KC2_C
    out["tests"]["KC2_C"] = {"prior_sd_common_d": sd_prior_d_C, "pass": bool(1.98e-3 <= sd_prior_d_C <= 2.04e-3)}

    # Noise-free centre across neighbouring ell under (C) + 4-class charge rows
    for ell in ELL_NEIGH:
        P_c = DP.wide_d(ell)
        xc0 = VW.gn(zj + [cb], d0 + [dq], P_c, x0)[0]
        H, _ = VW.normal(zj + [cb], d0 + [dq], xc0, P_c)
        chol = torch.linalg.cholesky(H)
        del H
        sdp = torch.sqrt(torch.diagonal(A @ torch.cholesky_solve(A.T.contiguous(), chol)))
        out["centre_neighbours"][key(ell)] = {"reading": n(A @ xc0), "sd_post": n(sdp), "common_d": float((A @ xc0)[32]), "common_d_sd": float(sdp[32])}
        del xc0, chol, sdp, P_c
        gc.collect()
        torch.cuda.empty_cache()

    # Main 2-copy held-out scan
    for c in range(NCOPY):
        train = [VW.add_noise(d, SEED + 100 * c + i) for i, d in enumerate(d0 + [dq])]
        held = [VW.add_noise(d, SEED + 100 * c + 50 + i) for i, d in enumerate(d0 + [dq])]
        for ell in ELLS:
            score_mass = lambda x: [B.chi2(B.stats(x), d) for B, d in zip(zj, held[:2])]
            score_q = lambda x: cb.chi2(cb.stats(x), held[2])

            P_w = S2.prior(ell)
            xw = VW.gn(zj, train[:2], P_w, x0)[0]
            sw = score_mass(xw)
            qw = score_q(xw)
            if c == 0 and abs(ell - 0.25) < 1e-9:
                xz = VW.gn(zj + [cb], train[:2] + [cb.zeroed(train[2])], P_w, x0)[0]
                H, _ = VW.normal(zj, train[:2], xw, P_w)
                chol = torch.linalg.cholesky(H)
                del H
                sd = torch.sqrt(torch.diagonal(A @ torch.cholesky_solve(A.T.contiguous(), chol)))
                v = float(torch.max(torch.abs(A @ (xz - xw)) / sd))
                out["tests"]["KC1_C"] = {"largest_difference_in_posterior_errors": v, "pass": bool(v < 1e-6)}
                log("KC1_C: zeroed ChargeBlock4 vs mass-only under present prior: %.2e posterior errors -> %s" % (v, v < 1e-6))
                del xz, chol, sd
            del xw, P_w
            gc.collect()
            torch.cuda.empty_cache()

            P_c = DP.wide_d(ell)
            xc = VW.gn(zj + [cb], train, P_c, x0)[0]
            sc = score_mass(xc)
            qc = score_q(xc)
            del xc, P_c
            gc.collect()
            torch.cuda.empty_cache()

            r = {
                "without_mass": sw,
                "with_mass": sc,
                "sum_without_mass": float(sum(sw[0]) + sum(sw[1])),
                "sum_with_mass": float(sum(sc[0]) + sum(sc[1])),
                "without_charge_chi2": qw,
                "with_charge_chi2": qc,
                "sum_without_all": float(sum(sw[0]) + sum(sw[1]) + sum(qw)),
                "sum_with_all": float(sum(sc[0]) + sum(sc[1]) + sum(qc)),
            }
            r["with_minus_without_mass"] = r["sum_with_mass"] - r["sum_without_mass"]
            r["with_minus_without_all"] = r["sum_with_all"] - r["sum_without_all"]

            out["scan"].setdefault("copy_%d" % c, {})[key(ell)] = r
            log("  copy %d ell %-8.4g mass chi2: without %.2f, with(C) %.2f (%+.3f) ; +q: without %.2f, with(C) %.2f (%+.3f) (%.0fs)"
                % (c, ell, r["sum_without_mass"], r["sum_with_mass"], r["with_minus_without_mass"],
                   r["sum_without_all"], r["sum_with_all"], r["with_minus_without_all"], time.time() - t0))
            dump()

    recs, SB.RECORDS[:] = list(SB.RECORDS), []
    ends = [r["end_point"]["full_step_in_posterior_errors"] for r in recs if "end_point" in r]
    above_valve = int(sum(v > SB.VALVE for v in ends))
    out["tests"]["KC_valve"] = {"solves": len(recs), "largest_end_step": max(ends) if ends else None,
                                "solves_above_valve": above_valve, "pass": bool(above_valve == 0)}
    out["solver"] = {"solves": len(recs), "iterations": [r["iterations_done"] for r in recs],
                     "largest_full_step_at_an_end_point": max(ends) if ends else None,
                     "solves_above_valve": above_valve,
                     "solves_with_five_failed_before_last": int(sum(any(i["all_five_trials_failed"] for i in r["iterations"][:-1]) for r in recs))}

    tilts_025 = []
    for c, S in out["scan"].items():
        ks = sorted(S, key=lambda q: -float(q))
        bw_m = min(ks, key=lambda q: S[q]["sum_without_mass"])
        bc_m = min(ks, key=lambda q: S[q]["sum_with_mass"])
        bc_a = min(ks, key=lambda q: S[q]["sum_with_all"])
        S["choice"] = {"without_mass": float(bw_m), "with_mass": float(bc_m), "with_all": float(bc_a)}
        if "0.353553" in S and "0.25" in S and "0.176777" in S:
            t1 = S["0.25"]["with_minus_without_mass"] - S["0.353553"]["with_minus_without_mass"]
            t2 = S["0.176777"]["with_minus_without_mass"] - S["0.25"]["with_minus_without_mass"]
            tilts_025.extend([abs(t1), abs(t2)])

    if not SMOKE:
        cn = out["centre_neighbours"]
        d025 = cn["0.25"]["common_d"]
        sd025 = cn["0.25"]["common_d_sd"]
        d_shift = max(abs(cn["0.353553"]["common_d"] - d025) / sd025, abs(cn["0.176777"]["common_d"] - d025) / sd025)
        out["predictions"]["PL1_C"] = {"max_step_tilt_around_0p25": max(tilts_025) if tilts_025 else None, "hit": bool(tilts_025 and max(tilts_025) <= 2.5)}
        out["predictions"]["PL2_C"] = {"max_common_d_shift_in_sd": float(d_shift), "hit": bool(d_shift < 0.15)}

    out["wall_s"] = time.time() - t0
    dump()
    log("tests: " + json.dumps(out["tests"]))
    if out["predictions"]:
        log("predictions: " + json.dumps(out["predictions"]))
    log("done in %.0fs" % out["wall_s"])


if __name__ == "__main__":
    main()
