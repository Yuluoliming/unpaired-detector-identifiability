# -*- coding: utf-8 -*-
"""Validation worlds of the field configuration WITH the 116 charge rows in the solve.  SANDBOX (probe); GPU.

Label: probe, sandbox; my check (Fable); sandbox seeds; nothing here is a result or may be quoted.
No charge-signed quantity of the data is read: the charge rows take their values from the chain (closed worlds); the
data enter the charge block only through the sums that do not carry the charge's sign (qc_data_z.npz, as on 12-09).

Why.  Ziqing decided on 2026-12-10 that the charge rows are part of the main configuration.  The validation of
section 8.6 (worlds, pull against the expected centre, scatter H^-1 (H - P) H^-1, e = N pbar^T R^+ pbar) was run in
the sandbox on 2026-12-09 WITHOUT the charge rows (vp_worlds.py), and the charge rows were run in closed worlds
WITHOUT the pull machinery (qc_run.py).  Before the text is frozen and the formal run is drafted, the two have to
have run together once: this is that run.  Solver: sb_solve.gn (the bookkeeping decided on 2026-12-10).

Worlds (truth; each: noise-free centre by the data procedure, two passes; then NREP noisy copies from the centre)
  empty   zero fields
  M       kernel + the family layer (kbase2) + the simulated map
  inj0    the solution on data (no copies; the reference of the injection)
  inj1    inj0 + the injection of vp_worlds.py (scale and K of each eta bin by 3 posterior errors with alternating
          signs; O + 1e-3 cos phi) + a common d of 1e-3 (new: the quantity the charge rows are there for)
Readings: the 216 of section 8.5, and beside them the common d (the mean of the 96 cell means of O; not a test of
its own).  Noise seeds: those of vp_worlds.py for the mass rows (on purpose, see PW6); the charge rows of a copy take
the copy's seed + 2.

Known answers (written 2026-12-10 before any run)
  KW1  empty world: the centre is zero, largest |centre| below 1e-6 posterior errors.
  KW2  inj0 (the truth is a field vector): centre - truth = -H^-1 P x_truth within 0.05 posterior errors (217).
  KW3  world M with the charge block's weights set to zero reproduces the centre of world M stored by the sandbox of
       2026-12-09 (vp_worlds<TAG>.json) within 1e-6 of the stored posterior errors (216 readings); judged only if no
       iteration before the last of either pass had all five trials fail (the two solvers differ only there).
Predictions (written 2026-12-10 before any run; probabilities)
  PW1 (0.70)  the pull r.m.s. over the 216 readings and the copies is between 0.93 and 1.07 in each of the three
              noisy worlds (12-09 without charge rows: 1.020, 1.003, 0.938).
  PW2 (0.70)  e is below the line 311.2 in each noisy world, and between 150 and 270.
  PW3 (0.70)  the pull of the common d: r.m.s. over the 3 x NREP copies between 0.7 and 1.3.
  PW4 (0.70)  the injected common d is found back in the expected centre at 0.85 to 0.92 of its size (the closed
              world of 12-09: 0.885); scale, K and the O harmonic at 0.90 to 1.05 as on 12-09.
  PW5 (0.60)  the chi2 of the charge rows in the copies, each minus its world's noise-free value: mean between 102
              and 117, standard deviation between 10 and 20 (null of 12-09: 109.3, width 14.8).
  PW6 (0.80)  with the same seeds for the mass rows, the pulls of scale, K, L and of the cell means of E of every
              copy differ from those stored on 12-09 by less than 0.1 (the charge rows do not disturb what the mass
              rows fix).
  PW7 (0.60)  no solve has a full step at its end point above the valve (0.05 posterior errors), and at most one
              reaches the iteration cap.

usage: python -B vq_worlds.py [--smoke]        -> vq_worlds<_smoke>.json
       [VQ_WORLDS=empty,M,inj0,inj1] [VQ_NREP=8]
       (wiring check on the CPU while the GPU is busy: CUDA_VISIBLE_DEVICES=-1 QC_CPU=1 VQ_NREP=1 python -B vq_worlds.py --smoke)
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
import qc_block as QB  # noqa: E402  (reads --smoke from sys.argv; QC_CPU=1 for the CPU)
import sb_solve as SB  # noqa: E402

VW, M, ND, S2 = QB.VW, QB.M, QB.ND, QB.S2
SP, G, DA = VW.SP, VW.G, VW.DA
T64, NU, NG, OFF = QB.T64, QB.NU, QB.NG, QB.OFF
NPg, NEg = S2.NPg, S2.NEg
SMOKE, TAG = M.SMOKE, M.TAG
NREP = int(os.environ.get("VQ_NREP", "2" if SMOKE else "8"))
SEED, ALL, GROUPS = VW.SEED, VW.ALL, VW.GROUPS
WORLDS = [w for w in os.environ.get("VQ_WORLDS", "empty,M,inj0,inj1").split(",") if w]
INJ_D = 1e-3
LINE_E = 311.19
n = VW.n


def charge_rows(cb, truth):
    """Noise-free pseudo-data of the charge rows at the world's truth (None: the family layer and the simulated map)."""
    cb.truth_x = truth
    st = cb.stats("truth")
    return {"y_r": st["mean"].clone(), "w_r": cb.w_r, "y_mu": cb.empty, "w_mu": cb.empty, "y_v": cb.empty, "w_v": cb.empty}


def flags(recs):
    """What the solver's records say of a list of solves."""
    ep = [r["end_point"]["full_step_in_posterior_errors"] for r in recs if r.get("end_point")]
    return {"solves": len(recs), "iterations": [r["iterations_done"] for r in recs],
            "five_failed_before_the_last_iteration": [i for i, r in enumerate(recs) if any(it["all_five_trials_failed"] for it in r["iterations"][:-1])],
            "not_stopped_on_the_stop_line": [i for i, r in enumerate(recs) if not r["stopped_on_the_stop_line"]],
            "largest_full_step_at_an_end_point": max(ep) if ep else None, "above_the_valve": int(sum(v > SB.VALVE for v in ep))}


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    ND.KSS_Z = VW.KSS
    out = {"label": "probe, sandbox; validation worlds with the charge rows in the solve; nothing here is a result", "smoke": SMOKE, "nrep": NREP, "seed": SEED,
           "worlds": {}, "tests": {}}
    jpath = os.path.join(HERE, "vq_worlds%s.json" % TAG)
    dump = lambda: json.dump(out, open(jpath, "w", encoding="utf-8"), indent=1)
    W, T = out["worlds"], out["tests"]

    maps = M.load_map()
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    k = DA.model_kinematics(ND.NJ.RES["Z"]["cache"])
    chz.w = chz.w * T64(G.pair_pass(G.load_map(os.path.join(VW.GT, "gt_pass_map.npz")), k["ptp"], k["ep"], k["ptn"], k["en"]))
    for ch in (chz, chj):
        ch.mode = M.MAIN
        ch.set_split(True)
        ch.point(None)
    SP.install("wide")
    SB.install_gn(VW)
    gn, normal, add_noise, clean_rows = VW.gn, VW.normal, VW.add_noise, VW.clean_rows
    zj = [VW.BlockV("Z", chain=chz, var="_glob"), VW.BlockV("J", chain=chj, var="_rule")]
    cb = QB.ChargeBlock(chz, os.path.join(QC, "qc_data_z%s.npz" % TAG), tau_p=0.5)
    assert cb.nrow > 0, "no charge rows"
    allb = zj + [cb]
    P = S2.prior(ND.ELL)
    A216 = VW.readings()
    A = torch.cat([A216, A216[120:216].mean(dim=0, keepdim=True)], dim=0)        # row 216: the common d
    zero = torch.zeros(NU, dtype=P.dtype, device=P.device)
    out["rows"] = {"Z": [int(zj[0].nrow), int(zj[0].G)], "J": [int(zj[1].nrow), int(zj[1].G)], "charge": int(cb.nrow)}
    log("blocks: Z %d phi rows in %d groups, J/psi %d in %d, charge rows %d ; device %s ; %d copies per world   (%.0f s)"
        % (zj[0].nrow, zj[0].G, zj[1].nrow, zj[1].G, cb.nrow, P.device, NREP, time.time() - t0))

    gt_run = json.load(open(os.path.join(VW.GT, "gt_run%s.json" % TAG), encoding="utf-8"))["runs"]["main_n2.0"]
    x_data = T64(np.load(os.path.join(VW.GT, "gt_fields%s.npz" % TAG))["main_n2p0"])
    sd_data = np.array(gt_run["sd"])
    dx = np.zeros(NU)
    sign = np.where(np.arange(8) % 2 == 0, 1.0, -1.0)
    for be in range(8):
        rows = np.arange(be * 6, be * 6 + 6)
        cells = (rows[:, None] * NPg + np.arange(NPg)[None, :]).reshape(-1)
        dx[cells] += sign[be] * 3.0 * sd_data[be]
        dx[OFF["K"] + rows] += -sign[be] * 3.0 * sd_data[16 + be]
    phi96 = -math.pi + (np.arange(NPg) + 0.5) * 2.0 * math.pi / NPg
    dx[NG:2 * NG] += np.tile(VW.INJ_O * np.cos(phi96), NEg) + INJ_D
    inj = T64(dx)
    truths = {"empty": zero, "M": None, "inj0": x_data, "inj1": x_data + inj}
    old_path = os.path.join(VW.HERE, "vp_worlds%s.json" % TAG)
    old = json.load(open(old_path, encoding="utf-8"))["worlds"] if os.path.exists(old_path) else {}

    def world(name):
        tw = time.time()
        truth = truths[name]
        for B in zj:
            B.truth_x = truth
        M.set_model(zj, M.MAIN, "truth" if truth is None else truth)            # the rows of the world
        d0 = clean_rows(zj, False) + [charge_rows(cb, truth)]
        xt = S2.truth_vector(chz) if truth is None else truth
        SB.RECORDS[:] = []
        if name == "M" and "M" in old:                                          # KW3, before the world's own solve
            dz = d0[:2] + [cb.zeroed(d0[2])]
            M.set_model(zj, M.MAIN, None)
            xa = gn(allb, dz, P, zero)[0]
            M.set_model(zj, M.MAIN, xa)
            xz = gn(allb, dz, P, xa)[0]
            fl = flags(SB.RECORDS)
            v = float(np.max(np.abs(np.array(n(A216 @ xz)) - np.array(old["M"]["centre"])) / np.array(old["M"]["sd_post"])))
            judged = not fl["five_failed_before_the_last_iteration"]
            T["KW3"] = {"largest_difference_in_stored_posterior_errors": v, "iterations": fl["iterations"], "iterations_stored": old["M"]["iterations"],
                        "judged": judged, "pass": bool(v < 1e-6) if judged else None}
            log("KW3: world M with zero-weight charge rows against the centre stored on 12-09: %.2e posterior errors (iterations %s, stored %s) -> %s"
                % (v, fl["iterations"], old["M"]["iterations"], T["KW3"]["pass"]))
            del xa, xz, dz
            SB.RECORDS[:] = []
        M.set_model(zj, M.MAIN, None)                                           # the data procedure: pass 1
        xa, _, _, n1, _ = gn(allb, d0, P, zero)
        moved = M.set_model(zj, M.MAIN, xa)                                     # pass 2
        x0, parts0, pr0, n2, step0 = gn(allb, d0, P, xa)
        del xa
        H, jac = normal(allb, d0, x0, P)
        del jac
        chol = torch.linalg.cholesky(H)
        del H
        X = torch.cholesky_solve(A.T.contiguous(), chol)                        # H^-1 A^T
        Cpost = A @ X
        Crep = Cpost - X.T @ (P @ X)
        sdp, sdr = torch.sqrt(torch.diagonal(Cpost)), torch.sqrt(torch.clamp(torch.diagonal(Crep), min=1e-300))
        centre, tr = A @ x0, A @ xt
        w = {"truth": n(tr), "centre": n(centre), "sd_post": n(sdp), "sd_rep": n(sdr), "centre_minus_truth_in_post": n((centre - tr) / sdp),
             "linear_prior_term_in_post": n(-(X.T @ (P @ xt)) / sdp), "chi2_noise_free": parts0, "prior_term": pr0, "iterations": [n1, n2],
             "last_step": step0, "pairs_moved_before_pass_2": moved, "solver_of_the_centre": flags(SB.RECORDS), "replicas": []}
        SB.RECORDS[:] = []
        log("%s: centre after %d + %d iterations ; chi2 Z %s J/psi %s charge %.2f ; common d: truth %.3e centre %.3e +- %.2e ; largest |centre - truth| %.2f post. errors   (%.0f s)"
            % (name, n1, n2, " ".join("%.2f" % v for v in parts0[0]), " ".join("%.2f" % v for v in parts0[1]), parts0[2][0], float(tr[216]), float(centre[216]), float(sdp[216]),
               float(torch.max(torch.abs(centre - tr) / sdp)), time.time() - tw))
        nrep = 0 if name == "inj0" else NREP
        for kk in range(nrep):
            seed = SEED + 1000 * ALL.index(name) + 10 * kk
            dk = [add_noise(d, seed + i) for i, d in enumerate(d0)]
            xk, pk, prk, nk, _ = gn(allb, dk, P, x0)
            r = {"seed": seed, "pull": n((A @ (xk - x0)) / sdr), "chi2": pk, "prior_term": prk, "iterations": nk}
            w["replicas"].append(r)
            del xk, dk
            log("   copy %d (seed %d): %d iterations ; chi2 Z %s J/psi %s charge %.1f ; pull rms %.3f ; pull of the common d %+.2f   (%.0f s)"
                % (kk, seed, nk, " ".join("%.1f" % v for v in pk[0]), " ".join("%.1f" % v for v in pk[1]), pk[2][0],
                   float(np.sqrt(np.mean(np.square(r["pull"][:216])))), r["pull"][216], time.time() - tw))
        if w["replicas"]:
            pl = np.array([r["pull"] for r in w["replicas"]])
            w["pull_rms"] = {g: float(np.sqrt(np.mean(pl[:, a:b] ** 2))) for g, (a, b) in GROUPS.items()}
            w["pull_rms"]["all_216"] = float(np.sqrt(np.mean(pl[:, :216] ** 2)))
            w["pull_of_the_common_d"] = [float(v) for v in pl[:, 216]]
            w["share_within_1"] = float(np.mean(np.abs(pl[:, :216]) < 1.0))
            Rc = (Crep[:216, :216] / (sdr[:216, None] * sdr[None, :216])).cpu().numpy()
            pb = pl[:, :216].mean(axis=0)
            w["e"] = {"value": float(pl.shape[0] * pb @ np.linalg.pinv(Rc, rcond=1e-8, hermitian=True) @ pb), "rank": int(np.linalg.matrix_rank(Rc, tol=1e-8, hermitian=True)),
                      "copies": int(pl.shape[0])}
            w["charge_rows_chi2_minus_noise_free"] = [float(r["chi2"][2][0] - parts0[2][0]) for r in w["replicas"]]
            w["solver_of_the_copies"] = flags(SB.RECORDS)
            if name in old and old[name].get("replicas"):
                m = min(len(old[name]["replicas"]), pl.shape[0])
                same = all(old[name]["replicas"][i]["seed"] == w["replicas"][i]["seed"] for i in range(m))
                d = np.abs(pl[:m, :120] - np.array([old[name]["replicas"][i]["pull"][:120] for i in range(m)]))
                dO = np.abs(pl[:m, 120:216] - np.array([old[name]["replicas"][i]["pull"][120:216] for i in range(m)]))
                w["against_the_sandbox_of_12-09"] = {"same_seeds": bool(same), "copies": int(m), "largest_difference_scale_K_L_E": float(d.max()), "largest_difference_O": float(dO.max())}
        SB.RECORDS[:] = []
        W[name] = w
        dump()
        del chol, X, Cpost, Crep, x0, d0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for name in WORLDS:
        world(name)

    if "empty" in W:
        v = float(np.max(np.abs(np.array(W["empty"]["centre"]) / np.array(W["empty"]["sd_post"]))))
        T["KW1"] = {"largest_centre_in_posterior_errors": v, "pass": bool(v < 1e-6)}
    if "inj0" in W:
        d = np.abs(np.array(W["inj0"]["centre_minus_truth_in_post"]) - np.array(W["inj0"]["linear_prior_term_in_post"]))
        T["KW2"] = {"largest_difference_in_posterior_errors": float(d.max()), "common_d": float(d[216]), "by_group": {g: float(d[a:b].max()) for g, (a, b) in GROUPS.items()},
                    "pass": bool(d.max() < 0.05)}
    noisy = [w for w in ("empty", "M", "inj1") if w in W and W[w]["replicas"]]
    if noisy:
        T["PW1"] = {"pull_rms_216": {w: W[w]["pull_rms"]["all_216"] for w in noisy}, "by_group": {w: W[w]["pull_rms"] for w in noisy},
                    "hit": bool(all(0.93 <= W[w]["pull_rms"]["all_216"] <= 1.07 for w in noisy))}
        T["PW2"] = {"e": {w: W[w]["e"] for w in noisy}, "line": LINE_E, "hit": bool(all(150.0 <= W[w]["e"]["value"] <= 270.0 for w in noisy))}
        pd_ = np.array([v for w in noisy for v in W[w]["pull_of_the_common_d"]])
        T["PW3"] = {"pulls": [float(v) for v in pd_], "rms": float(np.sqrt(np.mean(pd_ ** 2))), "mean": float(pd_.mean()), "hit": bool(0.7 <= np.sqrt(np.mean(pd_ ** 2)) <= 1.3)}
        cq = np.array([v for w in noisy for v in W[w]["charge_rows_chi2_minus_noise_free"]])
        T["PW5"] = {"copies": int(cq.size), "mean": float(cq.mean()), "sd": float(cq.std(ddof=1)) if cq.size > 1 else None,
                    "hit": bool(cq.size > 1 and 102.0 <= cq.mean() <= 117.0 and 10.0 <= cq.std(ddof=1) <= 20.0)}
        ag = {w: W[w].get("against_the_sandbox_of_12-09") for w in noisy}
        have = [v for v in ag.values() if v]
        T["PW6"] = {"by_world": ag, "hit": bool(have and all(v["same_seeds"] and v["largest_difference_scale_K_L_E"] < 0.1 for v in have)) if have else None}
        sv = [W[w][k] for w in W for k in ("solver_of_the_centre", "solver_of_the_copies") if k in W[w]]
        T["PW7"] = {"above_the_valve": int(sum(s["above_the_valve"] for s in sv)), "largest_full_step_at_an_end_point": max(s["largest_full_step_at_an_end_point"] for s in sv),
                    "solves_not_stopped_on_the_stop_line": int(sum(len(s["not_stopped_on_the_stop_line"]) for s in sv)),
                    "solves_with_five_failed_before_the_last_iteration": int(sum(len(s["five_failed_before_the_last_iteration"]) for s in sv)), "solves": int(sum(s["solves"] for s in sv))}
        T["PW7"]["hit"] = bool(T["PW7"]["above_the_valve"] == 0 and T["PW7"]["solves_not_stopped_on_the_stop_line"] <= 1)
    if "inj0" in W and "inj1" in W:
        got, want = np.array(W["inj1"]["centre"]) - np.array(W["inj0"]["centre"]), (A @ inj).cpu().numpy()
        ratio = got[:16] / want[:16]
        amp = lambda v: (2.0 / 12.0) * (np.array(v)[120:216].reshape(8, 12) * np.cos(VW.PHI12)[None, :]).sum(axis=1)
        ro = amp(got) / amp(want)
        rd = float(got[216] / want[216])
        T["PW4"] = {"common_d_ratio": rd, "scale_ratio": [float(v) for v in ratio[0:8]], "K_ratio": [float(v) for v in ratio[8:16]], "O_harmonic_ratio": [float(v) for v in ro],
                    "hit": bool(0.85 <= rd <= 0.92 and ratio.min() >= 0.90 and ratio.max() <= 1.05 and ro.min() >= 0.90 and ro.max() <= 1.05)}
    out["wall_s"] = time.time() - t0
    dump()
    log("tests: " + json.dumps(T))
    log("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
