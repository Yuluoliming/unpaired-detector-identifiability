# -*- coding: utf-8 -*-
"""Closed worlds Q0 to Q4 of the charge rows (probe; GPU for the full run; --cpu --smoke for a wiring check on the CPU).

Label: probe; my check, no second implementation.  Seeds are probe seeds.  Nothing here is a result.
Design, worlds, known answers KQ1-KQ4 and predictions PQ1-PQ6: DESIGN.md of this folder (written before any run; not edited).
Extra known answer written with the code (before any run):
  KQ0  the pT of the positive and negative muon that the charge block computes, put into the mass formula, give the
       chain's own mass (mode 'off', random small fields): largest difference below 1e-9 GeV.
  KD   (qc_data.py) the data sums reproduce gt_data_z.json's sum of s.

Procedure of a world (as vp_worlds.py): pseudo-data = rows of the chain at the world's truth (a field vector; Z, J/psi
mass rows by BlockD.pseudo with truth_x, the charge rows by ChargeBlock.pseudo), noise at the data's size.  Expected
centre = the data procedure on the noise-free rows (pass 1: rows from the kernel's random part; pass 2: rows at the pass-1
solution), without the charge rows and with them (same mass-row pseudo-data).  Posterior H^-1 at the centre; NREP noisy
copies solved from the centre with the rows held there (seeds SEED + ...), same noise on the mass rows in both sets.
Readings (33): scale, K, L, phi-average of O (8 coarse eta bins each), the common d (the average of the 8).

usage: python -B qc_run.py [--smoke] [--cpu] [--worlds Q0,Q1,Q2,Q3,Q4] [--nrep 3] [--skip-kq3]
"""
import argparse
import json
import math
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--worlds", default="Q0,Q1,Q2,Q3,Q4")
ap.add_argument("--nrep", type=int, default=-1)
ap.add_argument("--skip-kq3", action="store_true")
ARGS = ap.parse_args()
if ARGS.cpu:
    os.environ["QC_CPU"] = "1"
import numpy as np  # noqa: E402
import torch  # noqa: E402
import qc_block as QB  # noqa: E402

VW, M, ND, S2, SP, G = QB.VW, QB.M, QB.ND, QB.S2, QB.VW.SP, QB.VW.G
HERE = QB.HERE
T64, NU, NG, NPg, OFF = QB.T64, QB.NU, QB.NG, S2.NPg, QB.OFF
SMOKE, TAG = M.SMOKE, M.TAG
NREP = ARGS.nrep if ARGS.nrep >= 0 else (1 if SMOKE else 3)
SEED = 884000 if SMOKE else 20262201
DATA_NPZ = os.path.join(HERE, "qc_data_z%s.npz" % TAG)
INJ = 1e-3
EFF = 0.01
WORLDS = [w for w in ARGS.worlds.split(",") if w]


def n(t):
    return [float(v) for v in (t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)).reshape(-1)]


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    ND.KSS_Z = VW.KSS
    out = {"label": "probe, closed worlds; the charge rows in the chain; nothing here is a result", "smoke": SMOKE, "nrep": NREP, "seed": SEED, "worlds": {}, "tests": {}}
    jpath = os.path.join(HERE, "qc_run%s.json" % TAG)
    if os.path.exists(jpath):
        out["worlds"].update(json.load(open(jpath, encoding="utf-8"))["worlds"])
    dump = lambda: json.dump(out, open(jpath, "w", encoding="utf-8"), indent=1)
    W, T = out["worlds"], out["tests"]

    maps = M.load_map()
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    k = QB.VW.DA.model_kinematics(ND.NJ.RES["Z"]["cache"])
    chz.w = chz.w * T64(G.pair_pass(G.load_map(os.path.join(VW.GT, "gt_pass_map.npz")), k["ptp"], k["ep"], k["ptn"], k["en"]))
    for ch in (chz, chj):
        ch.mode = M.MAIN
        ch.set_split(True)
        ch.point(None)
    SP.install("wide")
    bz, bj = QB.BlockQ("Z", chain=chz, var="_glob"), QB.VW.BlockV("J", chain=chj, var="_rule")
    zj = [bz, bj]
    cb = QB.ChargeBlock(chz, DATA_NPZ, tau_p=0.5)
    assert cb.nrow > 0, "no charge rows"
    P = S2.prior(ND.ELL)
    A = QB.readings33()
    zero = torch.zeros(NU, dtype=P.dtype, device=P.device)
    sd0 = torch.sqrt(torch.diagonal(A @ torch.linalg.solve(P, A.T)))
    out["rows"] = {"Z": [int(bz.nrow), int(bz.G)], "J": [int(bj.nrow), int(bj.G)], "charge": int(cb.nrow),
                   "charge_hi": int((cb.used % 2 == 0).sum()), "charge_lo": int((cb.used % 2 == 1).sum())}
    log("blocks: Z %d phi rows / %d groups, J/psi %d / %d, charge rows %d (hi %d, lo %d); device %s   (%.0f s)"
        % (bz.nrow, bz.G, bj.nrow, bj.G, cb.nrow, out["rows"]["charge_hi"], out["rows"]["charge_lo"], P.device, time.time() - t0))

    x_data = T64(np.load(os.path.join(VW.GT, "gt_fields%s.npz" % TAG))["main_n2p0"])
    eta_row = S2.ETA_ROW
    Q1 = zero.clone()
    Q1[NG:2 * NG] = INJ
    Q2 = zero.clone()
    Q2[NG:2 * NG] = T64(np.repeat(np.where(np.abs(eta_row) < 1.2, INJ, -INJ), NPg))
    truths = {"Q0": zero, "Q1": Q1, "Q2": Q2, "Q3": zero, "Q4": x_data}
    d_true = lambda nm: [float(v) for v in n(A @ truths[nm])]

    # ------------------------------------------------------------------ known answers that need no world
    if True:
        ch = chz
        ch.mode = "off"
        ch.point(None)
        xr = T64(np.random.default_rng(5).normal(0.0, 1e-3, NU))
        worst = 0.0
        sl = slice(0, min(ch.n, 400000))
        with torch.no_grad():
            for s_ in [sl]:
                v = cb.vals(xr, s_)
                pt, _ = cb.muons(v, s_)
                worst = max(worst, float(torch.max(torch.abs(cb.mass_from_pt(pt, s_) - ch.mass(v, s_)))))
        ch.mode = M.MAIN
        ch.point(None)
        T["KQ0"] = {"largest_difference_GeV": worst, "pass": bool(worst < 1e-9)}
        log("KQ0: mass from the charge block's pT against the chain's mass, largest difference %.2e GeV -> %s" % (worst, worst < 1e-9))
        xp = 0.5 * x_data
        v_o = zero.clone()
        v_o[NG:2 * NG] = 1.0
        sd_row = 1.0 / torch.sqrt(cb.w_r)
        cb.hold = True
        _, Jh, _, _ = cb.stats_and_jac(xp)
        cb.hold = False
        dd = Jh @ v_o
        rel = float(torch.max(torch.abs(dd / (2.0 / 45.0) - 1.0)))
        T["KQ1"] = {"largest_relative_difference_from_2_over_45": rel, "rows": cb.nrow, "pass": bool(rel < 1e-6)}
        log("KQ1: membership held, dQ/dd of every row against 2/45: largest relative difference %.2e -> %s" % (rel, rel < 1e-6))
        _, Ja, _, _ = cb.stats_and_jac(xp)
        ad = Ja @ v_o
        h = 1e-5
        fd = (cb.stats(xp + h * v_o)["mean"] - cb.stats(xp - h * v_o)["mean"]) / (2.0 * h)
        err = torch.abs(ad - fd) * 1e-3
        line = torch.maximum(0.02 * torch.abs(ad) * 1e-3, 0.02 * sd_row)
        T["KQ2"] = {"largest_error_over_line": float(torch.max(err / line)), "rows": cb.nrow, "response_range_per_unit_d": [float(ad.min()), float(ad.max())],
                    "pass": bool(torch.all(err <= line))}
        log("KQ2: autograd against central difference (h 1e-5) for a common d, largest (difference / line) %.3f, response %.4f to %.4f per unit d -> %s"
            % (T["KQ2"]["largest_error_over_line"], T["KQ2"]["response_range_per_unit_d"][0], T["KQ2"]["response_range_per_unit_d"][1], T["KQ2"]["pass"]))
        del Jh, Ja
        dump()

    # ------------------------------------------------------------------ worlds
    def solve_set(blocks, data, label, nrep, seed0):
        t1 = time.time()
        M.set_model(zj, M.MAIN, None)
        xa, _, _, n1, _ = VW.gn(blocks, data, P, zero)
        M.set_model(zj, M.MAIN, xa)
        x0, parts, pr, n2, step = VW.gn(blocks, data, P, xa)
        del xa
        H, jac = VW.normal(blocks, data, x0, P)
        chol = torch.linalg.cholesky(H)
        del H, jac
        X = torch.cholesky_solve(A.T, chol)
        sdp = torch.sqrt(torch.diagonal(A @ X))
        r = {"centre": n(A @ x0), "sd_post": n(sdp), "rho": n(sdp / sd0), "chi2": parts, "prior_term": pr, "iterations": [n1, n2], "last_step": step, "replicas": []}
        for kk in range(nrep):
            seed = seed0 + 10 * kk
            dk = [VW.add_noise(d, seed + i) for i, d in enumerate(data)]
            xk, pk, _, nk, _ = VW.gn(blocks, dk, P, x0)
            r["replicas"].append({"seed": seed, "reading": n(A @ xk), "chi2": pk, "iterations": nk})
            del xk, dk
        log("   %-12s centre after %d + %d iterations ; chi2 Z %s J %s%s ; common d %.3e +- %.2e (posterior / prior %.3f)   (%.0f s)"
            % (label, n1, n2, " ".join("%.1f" % v for v in parts[0]), " ".join("%.1f" % v for v in parts[1]),
               (" ; charge rows %.1f" % parts[2][0]) if len(parts) > 2 else "", r["centre"][32], r["sd_post"][32], r["rho"][32], time.time() - t1))
        del chol, X, x0
        torch.cuda.empty_cache()
        return r

    def mass_rows(name):
        for B in zj:
            B.truth_x = truths[name]
        bz.eff_amp = EFF if name == "Q3" else 0.0
        M.set_model(zj, M.MAIN, truths[name])
        d0 = VW.clean_rows(zj, False)
        bz.eff_amp = 0.0
        return d0

    def charge_rows(block, name):
        block.eff_amp = EFF if name == "Q3" else 0.0
        d = block.pseudo(truths[name])
        block.eff_amp = 0.0
        return d

    for name in WORLDS:
        tw = time.time()
        log("world %s" % name)
        d0 = mass_rows(name)
        dq = charge_rows(cb, name)
        w = {"truth": d_true(name), "tau_p": cb.tau_p, "charge_rows": cb.nrow}
        w["without"] = solve_set(zj, d0, "no charge", NREP, SEED + 1000 * ("Q0", "Q1", "Q2", "Q3", "Q4").index(name))
        w["with"] = solve_set(zj + [cb], d0 + [dq], "with charge", NREP, SEED + 1000 * ("Q0", "Q1", "Q2", "Q3", "Q4").index(name))
        if name == "Q0":                                        # KQ4: the driver's plumbing without rows equals the existing driver's
            M.set_model(zj, M.MAIN, None)
            x_a = VW.gn(zj, d0, P, zero)[0]
            M.set_model(zj, M.MAIN, None)
            x_b = VW.gn(zj + [cb], d0 + [cb.zeroed(dq)], P, zero)[0]
            H, _ = VW.normal(zj, d0, x_a, P)
            sdq = torch.sqrt(torch.diagonal(A @ torch.cholesky_solve(A.T, torch.linalg.cholesky(H))))
            v = float(torch.max(torch.abs(A @ (x_a - x_b)) / sdq))
            T["KQ4"] = {"largest_difference_in_posterior_errors": v, "pass": bool(v < 1e-6)}
            log("KQ4: [Z, J/psi] against [Z, J/psi, charge block with zero weights]: largest difference %.2e posterior errors -> %s" % (v, v < 1e-6))
            del x_a, x_b, H
        if name == "Q1" and not ARGS.skip_kq3:                 # KQ3: tau_P
            rec = {}
            for tp in (0.25, 1.0):
                cb2 = QB.ChargeBlock(chz, DATA_NPZ, tau_p=tp)
                cb2.truth_x = truths["Q1"]
                dq2 = cb2.pseudo(truths["Q1"])
                rec[tp] = solve_set(zj + [cb2], d0 + [dq2], "tau_P %.2f" % tp, 0, 0)
                rec[tp]["charge_rows"] = cb2.nrow
                del cb2
            main_d, sdm = w["with"]["centre"][32], w["with"]["sd_post"][32]
            diffs = {str(tp): (rec[tp]["centre"][32] - main_d) / sdm for tp in rec}
            T["KQ3"] = {"common_d_tau_0.5": main_d, "common_d_tau_0.25": rec[0.25]["centre"][32], "common_d_tau_1.0": rec[1.0]["centre"][32],
                        "differences_in_posterior_errors": diffs, "rows": {"0.25": rec[0.25]["charge_rows"], "0.5": cb.nrow, "1.0": rec[1.0]["charge_rows"]},
                        "pass": bool(max(abs(v) for v in diffs.values()) < 0.3)}
            log("KQ3: common d recovered with tau_P 0.25 / 0.5 / 1.0: %.4e %.4e %.4e ; differences %s posterior errors -> %s"
                % (rec[0.25]["centre"][32], main_d, rec[1.0]["centre"][32], diffs, T["KQ3"]["pass"]))
        W[name] = w
        dump()
        torch.cuda.empty_cache()
        log("world %s done (%.0f s)" % (name, time.time() - tw))

    # ------------------------------------------------------------------ predictions, judged as written in DESIGN.md
    P_ = out["predictions"] = {}
    sl = lambda v, a, b: np.array(v)[a:b]
    if "Q1" in W:
        a, b = W["Q1"]["without"], W["Q1"]["with"]
        rec_c = b["centre"][32]
        rec_r = [r["reading"][32] for r in b["replicas"]]
        within = abs(rec_c - INJ) / b["sd_post"][32]
        within_r = [abs(v - INJ) / b["sd_post"][32] for v in rec_r]
        P_["PQ1"] = {"without_rho_common_d": a["rho"][32], "with_rho_common_d": b["rho"][32], "with_centre_minus_injected_in_posterior_errors": within,
                     "with_replicas_minus_injected_in_posterior_errors": within_r,
                     "hit": bool(a["rho"][32] >= 0.9 and within <= 2.0 and all(v <= 2.0 for v in within_r) and 0.25 <= b["rho"][32] <= 0.45)}
    if "Q0" in W:
        b = W["Q0"]["with"]
        P_["PQ2"] = {"rho_of_the_phi_average_of_O_per_eta_bin_with": b["rho"][24:32], "without": W["Q0"]["without"]["rho"][24:32],
                     "bins_below_0.6_with": int(sum(v < 0.6 for v in b["rho"][24:32])), "hit": bool(sum(v < 0.6 for v in b["rho"][24:32]) >= 6)}
        worst = {}
        for lab in ("without", "with"):
            s = W["Q0"][lab]
            worst[lab] = float(max([abs(v) for v in [(r["reading"][i] - 0.0) / s["sd_post"][i] for r in s["replicas"] for i in range(24, 32)]] + [0.0]))
        P_["PQ3"] = {"largest_replica_O_over_posterior_error": worst, "replicas": NREP, "hit": bool(max(worst.values()) <= 2.0)}
    if "Q3" in W:
        v = W["Q3"]["with"]["centre"][32]
        P_["PQ4"] = {"faked_common_d": v, "faked_common_d_without_rows": W["Q3"]["without"]["centre"][32], "faked_O_per_eta_bin_with": W["Q3"]["with"]["centre"][24:32],
                     "hit": bool(0.5e-4 <= abs(v) <= 2e-4)}
    if "Q4" in W:
        a, b = W["Q4"]["without"], W["Q4"]["with"]
        mv = (np.array(b["centre"][0:24]) - np.array(a["centre"][0:24])) / np.array(a["sd_post"][0:24])
        P_["PQ5"] = {"scale_K_L_move_in_posterior_errors": [float(x) for x in mv], "largest": float(np.abs(mv).max()), "hit": bool(np.abs(mv).max() < 0.3)}
    if "Q2" in W:
        b = W["Q2"]["with"]
        want = np.where(np.abs(0.5 * (S2.ETA_ROW.reshape(8, 6)[:, 0] + S2.ETA_ROW.reshape(8, 6)[:, -1])) < 1.2, INJ, -INJ)
        ratio = np.array(b["centre"][24:32]) / want
        P_["PQ6"] = {"ratio_recovered_over_injected_per_eta_bin": [float(x) for x in ratio], "hit": bool(np.all(ratio > 0) and ratio.min() >= 0.7 and ratio.max() <= 1.1)}
    out["wall_s"] = time.time() - t0
    dump()
    log("tests: " + json.dumps(T))
    log("predictions: " + json.dumps(P_))
    log("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
