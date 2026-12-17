# -*- coding: utf-8 -*-
"""Posterior draws of the fields at the data solution 'main_n2.0' (probe; GPU; nothing here is a result).

Why.  The judgment of the held-out resonances (G4) divides "prediction minus measurement" by a total error that
contains the posterior of the fields carried to the predicted peak position and width.  That term has not been
computed.  The direct way: draw field vectors from the posterior N(x_hat, H^-1) of the data solve, build the
held-out templates with each draw, fit, and take the spread.  This script makes the draws; the templates and fits
are made with interp/gi_model.py and gi_fit.py.

What it does.  Rebuilds the two-pass configuration of gt_run.py 'main_n2.0' (rows of pass 2 = rows at the pass-1
solution), forms H = P + J^T W J at the stored solution x_hat (gt_fields.npz, key main_n2p0) with the functions of
the validation sandbox (vp_worlds.normal; not modified), and writes NDRAW draws x_hat + L^-T z (H = L L^T, z standard
normal) to gt_fields_post<TAG>.npz (keys central, draw00, draw01, ...).

Known answers (written 2026-12-09 before the first run)
  KP1  the posterior errors of scale, K, L per coarse eta bin from this H equal the stored ones of gt_run.json
       (sd[0:8], sd[16:24], sd[24:32]): largest relative difference below 1e-3.  (Not tighter: the stored ones come
       from the H of the solver's last iteration, formed one step before the end (ns_step2.solve returns that H);
       the last step was below 1e-3 of the prior scale.  Line set before the first run.)
  KP2  the stored solution is a root of the Gauss-Newton equation here too, to the solver's own stop line: the step
       H^-1 g at x_hat is below 1e-3 of the prior scale (S2.SCALE) in every unknown (the solver stopped when its last
       step was below that line; the step after it must not be larger).  The same step in posterior errors of the 216
       readings is reported, not judged.  (Restated before the first run: the first wording asked for 1e-3 posterior
       errors, which the solver's stop rule does not promise.)
  KP2b (added 2026-12-09 02:45, before the first run of this script, but after I had read the reference of the FGREV
       kit: one Gauss-Newton step from the pass-1 solution is 0.0044 of the scale on the full pools and 0.0148 on the
       smoke pools.  So KP2 as restated will probably not be met: the solver's stop rule bounds lam * dx, with lam as
       small as 1/32 after step halving, not dx itself.)  What the draws need is that x_hat is the centre of
       N(x_hat, H^-1) to a small fraction of its width: the step H^-1 g at x_hat is below 0.05 posterior errors in
       every one of the 216 readings (0.05 is the line of KV2 and KV3 of the validation sandbox).  KP2 stays and is
       judged as written; the gate for going on to the full run and to the templates is KP1, KP2b and KP3.
  KP3  every draw d satisfies d^T H d = z^T z to 1e-9 (relative): the draws have covariance H^-1.
Prediction
  PP1 (0.7) the largest |draw - central| over the 24 eta readings (scale, K, L), in posterior errors, lies between
            1.5 and 4 for the set of draws (12 draws x 24 readings; a check that nothing is degenerate).

usage: [NC_SMOKE=1] [GT_NDRAW=12] python -B gt_posterior_draws.py
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gt_run as GR  # noqa: E402

sys.path.insert(0, os.path.join(GR.PROBES, "2026-12-09_field_validation_sandbox"))
import vp_worlds as V  # noqa: E402   (functions only; its main() is not run)

M, ND, SP, DA, G, T64, TAG, SMOKE = GR.M, GR.ND, GR.SP, GR.DA, GR.G, GR.T64, GR.TAG, GR.SMOKE
S2, NU = V.S2, V.NU
NDRAW = int(os.environ.get("GT_NDRAW", "12"))
SEED = 884100 if SMOKE else 20262501                       # sandbox seeds; not to be reused by a formal run


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    maps = M.load_map()
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    k = DA.model_kinematics(ND.NJ.RES["Z"]["cache"])
    chz.w = chz.w * T64(G.pair_pass(G.load_map(os.path.join(HERE, "gt_pass_map.npz")), k["ptp"], k["ep"], k["ptn"], k["en"]))
    chains = (chz, chj)
    for ch in chains:
        ch.mode = M.MAIN
        ch.set_split(True)
        ch.point(None)
    SP.install("wide")

    def bd():
        blocks = [ND.BlockD("Z", chain=chz, var="_glob"), ND.BlockD("J", chain=chj, var="_rule")]
        return blocks, [blocks[0].data(2, kss=GR.KSS_RULE), blocks[1].data(2)]

    blocks, data = bd()
    xa, _ = ND.run(blocks, data, "pass 1", log, iters=GR.ITERS)
    del blocks, data
    torch.cuda.empty_cache()
    moved = [ch.point(xa) for ch in chains]
    del xa
    blocks, data = bd()
    x = T64(np.load(os.path.join(HERE, "gt_fields%s.npz" % TAG))["main_n2p0"])
    P = S2.prior(ND.ELL)
    H, jac = V.normal(blocks, data, x, P)
    del jac
    g = -(P @ x)
    for B, d in zip(blocks, data):
        st, Jr, Jm, Jv = B.stats_and_jac(x)
        g += B.white(Jr, d["w_r"]).T @ B.white(d["y_r"] - st["mean"], d["w_r"])
        del Jr
        for J, y, f, w in ((Jm, d["y_mu"], st["mu"], d["w_mu"]), (Jv, d["y_v"], st["v"], d["w_v"])):
            g += (J * torch.sqrt(w)[:, None]).T @ ((y - f) * torch.sqrt(w))
        del Jm, Jv
    torch.cuda.empty_cache()
    chol = torch.linalg.cholesky(H)
    A = V.readings()
    sd = torch.sqrt(torch.diagonal(A @ torch.cholesky_solve(A.T, chol)))
    step = torch.cholesky_solve(g[:, None], chol)[:, 0]
    rec = json.load(open(os.path.join(HERE, "gt_run%s.json" % TAG), encoding="utf-8"))["runs"]["main_n2.0"]
    sd_rec = np.array(rec["sd"])
    mine = sd.cpu().numpy()
    rel = np.concatenate([mine[0:8] / sd_rec[0:8], mine[8:16] / sd_rec[16:24], mine[16:24] / sd_rec[24:32]]) - 1.0
    T = {"KP1": {"largest_relative_difference": float(np.max(np.abs(rel))), "pass": bool(np.max(np.abs(rel)) < 1e-3)},
         "KP2": {"largest_step_in_units_of_the_prior_scale": float(torch.max(torch.abs(step) / S2.SCALE)),
                 "largest_step_of_a_reading_in_posterior_errors": float(torch.max(torch.abs(A @ step) / sd)),
                 "pass": bool(torch.max(torch.abs(step) / S2.SCALE) < 1e-3)}}
    sc = (torch.abs(step) / S2.SCALE).cpu().numpy()
    T["KP2"]["largest_step_by_block_E_O_K_L"] = [float(sc[0:4608].max()), float(sc[4608:9216].max()), float(sc[9216:9264].max()), float(sc[9264:9312].max())]
    T["KP2b"] = {"largest_step_of_a_reading_in_posterior_errors": float(torch.max(torch.abs(A @ step) / sd)),
                 "pass": bool(torch.max(torch.abs(A @ step) / sd) < 0.05)}
    rng = np.random.default_rng(SEED)
    Z = T64(rng.standard_normal((NDRAW, NU)))
    D = torch.linalg.solve_triangular(chol.T, Z.T, upper=True).T          # each row: L^-T z, covariance H^-1
    q = (torch.einsum("ki,ij,kj->k", D, H, D) / (Z * Z).sum(dim=1) - 1.0).abs().max()
    T["KP3"] = {"largest_relative_difference": float(q), "pass": bool(q < 1e-9)}
    dev = ((D @ A.T) / sd[None, :]).cpu().numpy()                         # draws minus central, in posterior errors, 216 readings
    big = float(np.max(np.abs(dev[:, :24])))
    T["PP1"] = {"largest_deviation_of_the_24_eta_readings": big, "hit": bool(1.5 <= big <= 4.0)}
    T["gate"] = bool(T["KP1"]["pass"] and T["KP2b"]["pass"] and T["KP3"]["pass"])
    fields = {"central": x.cpu().numpy()}
    for i in range(NDRAW):
        fields["draw%02d" % i] = (x + D[i]).cpu().numpy()
    np.savez(os.path.join(HERE, "gt_fields_post%s.npz" % TAG), **fields)
    out = {"label": "probe; posterior draws of the fields at the data solution main_n2.0; nothing here is a result", "smoke": bool(SMOKE), "draws": NDRAW,
           "seed": SEED, "pairs_whose_row_changed_before_pass_2": moved, "rows": [[int(B.nrow), int(B.G)] for B in blocks],
           "sd_post_216": [float(v) for v in mine], "deviation_in_posterior_errors": [[float(v) for v in r] for r in dev],
           "rms_of_the_deviations": float(np.sqrt(np.mean(dev ** 2))), "tests": T, "wall_s": time.time() - t0}
    json.dump(out, open(os.path.join(HERE, "gt_posterior_draws%s.json" % TAG), "w", encoding="utf-8"), indent=1)
    log("tests: " + json.dumps(T))
    log("rms of (draw - central) / posterior error over %d draws x 216 readings: %.3f   (%.0f s)" % (NDRAW, out["rms_of_the_deviations"], time.time() - t0))


if __name__ == "__main__":
    main()
