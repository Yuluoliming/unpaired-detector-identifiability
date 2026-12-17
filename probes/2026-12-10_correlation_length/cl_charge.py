# -*- coding: utf-8 -*-
"""Do the charge rows change which correlation length the held-out mass rows choose?  PROBE, closed world, GPU.

Label: probe; my check (Fable), no second implementation.  Nothing here is a result; no charge-signed quantity of the
data is read (the charge rows take their values from the chain).

Why.  cl_select.py chooses the correlation length on the mass rows alone, because the data's charge rows may not be
read before the reading table is frozen (2026-11-22) and the length has to be fixed before the freeze.  The claim
behind that: the charge rows carry the level of O per eta bin and nothing about the structure the smoothness prior
acts on, so having them in the training does not change the held-out curve of the mass rows.  This script measures it.

World: truth = the solution on data (gt_fields.npz, main_n2p0); pseudo-data of the Z and J/psi mass rows and of the
116 charge rows at that truth, noise of the data's size (qc_run.py's world Q4, the same blocks).  The rows are held at
the pass-1 solution of the noise-free centre (the shortcut of vp_worlds.py).  For each of NCOPY training copies and
each length: solve without and with the charge rows, starting at the centre; score = chi2 of an independent noisy
copy of the MASS rows at that solution (the "second copy" way of choosing of the sandbox of 2026-12-03; the model
pairs are the same in training and score, which is harmless here: only the difference with / without is read).

Known answer (written before any run)
  KC1  with the charge rows' weights set to zero the solution equals the one without the charge block: largest
       difference of the 33 readings below 1e-6 posterior errors (first copy, ell = 0.25).
Predictions (written 2026-12-10 before any run; probabilities)
  PC1 (0.8)  in every training copy the smallest held-out chi2 is at the same length with and without the charge rows.
  PC2 (0.7)  at every length and in every copy the held-out chi2 with the charge rows differs from the one without
             by less than 2.0, while the curve itself moves by more than 10 between two neighbouring lengths somewhere.

usage: python -B cl_charge.py [--smoke]     -> cl_charge<_smoke>.json
       (wiring check on the CPU while the GPU is busy: CUDA_VISIBLE_DEVICES=-1 QC_CPU=1 python -B cl_charge.py --smoke)
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
QC = os.path.join(PROBES, "2026-12-09_charge_rows_in_the_chain")
sys.path.insert(0, QC)
sys.path.insert(0, os.path.join(PROBES, "2026-12-10_solver_bookkeeping"))
import torch  # noqa: E402
import qc_block as QB  # noqa: E402  (reads --smoke from sys.argv)
import sb_solve as SB  # noqa: E402

VW, M, ND, S2 = QB.VW, QB.M, QB.ND, QB.S2
SP, G = VW.SP, VW.G
T64, NU = QB.T64, QB.NU
SMOKE, TAG = M.SMOKE, M.TAG
GRID = [0.5 / math.sqrt(2.0) ** k for k in range(5)]
ELLS = GRID[2:4] if SMOKE else GRID
NCOPY = 1 if SMOKE else 2
SEED = 885000 if SMOKE else 20262301
key = lambda e: "%.6g" % e


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    ND.KSS_Z = VW.KSS
    out = {"label": "probe, closed world; the charge rows and the choice of the correlation length; nothing here is a result", "smoke": SMOKE,
           "ells": ELLS, "copies": NCOPY, "seed": SEED, "scan": {}}
    maps = M.load_map()
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    k = VW.DA.model_kinematics(ND.NJ.RES["Z"]["cache"])
    chz.w = chz.w * T64(G.pair_pass(G.load_map(os.path.join(VW.GT, "gt_pass_map.npz")), k["ptp"], k["ep"], k["ptn"], k["en"]))
    for ch in (chz, chj):
        ch.mode = M.MAIN
        ch.set_split(True)
        ch.point(None)
    SP.install("wide")
    SB.install_gn(VW)
    SB.END_CHECK = False
    bz, bj = QB.BlockQ("Z", chain=chz, var="_glob"), VW.BlockV("J", chain=chj, var="_rule")
    zj = [bz, bj]
    cb = QB.ChargeBlock(chz, os.path.join(QC, "qc_data_z%s.npz" % TAG), tau_p=0.5)
    A = QB.readings33()
    truth = T64(np.load(os.path.join(VW.GT, "gt_fields%s.npz" % TAG))["main_n2p0"])
    for B in zj:
        B.truth_x = truth
    M.set_model(zj, M.MAIN, truth)
    d0 = VW.clean_rows(zj, False)
    dq = cb.pseudo(truth)
    P0 = S2.prior(ND.ELL)
    zero = torch.zeros(NU, dtype=P0.dtype, device=P0.device)
    M.set_model(zj, M.MAIN, None)
    xa = VW.gn(zj + [cb], d0 + [dq], P0, zero)[0]
    M.set_model(zj, M.MAIN, xa)                                  # the rows stay here for everything below
    x0 = VW.gn(zj + [cb], d0 + [dq], P0, xa)[0]
    del xa
    SB.RECORDS[:] = []
    log("centre found ; Z %d phi rows, J/psi %d, charge rows %d   (%.0f s)" % (bz.nrow, bj.nrow, cb.nrow, time.time() - t0))
    T = out["tests"] = {}
    for c in range(NCOPY):
        train = [VW.add_noise(d, SEED + 100 * c + i) for i, d in enumerate(d0 + [dq])]
        held = [VW.add_noise(d, SEED + 100 * c + 50 + i) for i, d in enumerate(d0)]
        for ell in ELLS:
            P = S2.prior(ell)
            xw = VW.gn(zj, train[:2], P, x0)[0]
            xc = VW.gn(zj + [cb], train, P, x0)[0]
            score = lambda x: [B.chi2(B.stats(x), d) for B, d in zip(zj, held)]
            sw, sc = score(xw), score(xc)
            r = {"without": sw, "with": sc, "sum_without": float(sum(sw[0]) + sum(sw[1])), "sum_with": float(sum(sc[0]) + sum(sc[1]))}
            r["with_minus_without"] = r["sum_with"] - r["sum_without"]
            if c == 0 and abs(ell - 0.25) < 1e-9:
                xz = VW.gn(zj + [cb], train[:2] + [cb.zeroed(train[2])], P, x0)[0]
                H, jac = VW.normal(zj, train[:2], xw, P)
                del jac
                sd = torch.sqrt(torch.diagonal(A @ torch.cholesky_solve(A.T.contiguous(), torch.linalg.cholesky(H))))
                v = float(torch.max(torch.abs(A @ (xz - xw)) / sd))
                T["KC1"] = {"largest_difference_in_posterior_errors": v, "pass": bool(v < 1e-6)}
                log("KC1: charge block with zero weights against no charge block: %.2e posterior errors -> %s" % (v, v < 1e-6))
                del xz, H, sd
            out["scan"].setdefault("copy %d" % c, {})[key(ell)] = r
            del xw, xc, P
            torch.cuda.empty_cache()
            log("  copy %d ell %-8.4g held-out chi2 of the mass rows: without %.2f, with %.2f (difference %+.3f)   (%.0f s)"
                % (c, ell, r["sum_without"], r["sum_with"], r["with_minus_without"], time.time() - t0))
            json.dump(out, open(os.path.join(HERE, "cl_charge%s.json" % TAG), "w", encoding="utf-8"), indent=1)
    recs, SB.RECORDS[:] = list(SB.RECORDS), []
    out["solver"] = {"solves": len(recs), "iterations": [r["iterations_done"] for r in recs],
                     "solves_with_five_failed_before_the_last_iteration": int(sum(any(i["all_five_trials_failed"] for i in r["iterations"][:-1]) for r in recs))}
    P_ = out["predictions"] = {}
    same, diffs, steps = [], [], []
    for c, S in out["scan"].items():
        ks = sorted(S, key=lambda q: -float(q))
        bw, bc = min(ks, key=lambda q: S[q]["sum_without"]), min(ks, key=lambda q: S[q]["sum_with"])
        same.append(bool(bw == bc))
        diffs += [abs(S[q]["with_minus_without"]) for q in ks]
        steps += [abs(S[a]["sum_without"] - S[b]["sum_without"]) for a, b in zip(ks[:-1], ks[1:])]
        out["scan"][c]["choice"] = {"without": float(bw), "with": float(bc)}
    P_["PC1"] = {"same_choice_per_copy": same, "hit": bool(all(same))}
    P_["PC2"] = {"largest_difference_with_minus_without": float(max(diffs)), "largest_step_between_neighbouring_lengths": float(max(steps)) if steps else None,
                 "hit": bool(max(diffs) < 2.0 and steps and max(steps) > 10.0)}
    out["wall_s"] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, "cl_charge%s.json" % TAG), "w", encoding="utf-8"), indent=1)
    log("tests: " + json.dumps(T))
    log("predictions: " + json.dumps(P_))
    log("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
