# -*- coding: utf-8 -*-
"""Closed worlds of the charge rows in four classes under prior (C) (probe; GPU for the full run; --cpu --smoke for a
wiring check on the CPU).

Label: probe; my check (Fable), no second implementation.  Probe seeds.  Nothing here is a result.  No charge-signed
quantity of the data is read: the charge rows take their values from the chain (pseudo-data); the data give counts and
the mean of q^2 only (qf_data.py, qc_data.py).
Design, worlds, known answers KP0 to KP5 and predictions PF1 to PF12: DESIGN.md of this folder (written before any run).

What a world is (as qc_run.py of 2026-12-09): pseudo-data = rows of the chain at the world's truth (Z and J/psi mass
rows, charge rows), optionally with a fake efficiency of one charge in the pseudo-data only; noise at the data's size.
"with"     the data procedure on the noise-free rows with the charge rows (two passes), prior = --prior (C or present);
           posterior at the centre; noisy copies solved from the centre with the rows held there.
"without"  the same without the charge rows, under the PRESENT prior (the fallback of the reading table; the reference
           for how far scale, K, L move); centre only.
Readings (33): scale, K, L, phi-average of O per coarse eta bin (8 each), the common d.
Seeds: 20262201 + 1000 x world index (Q0 0, Q1 1, Q2 2, shape worlds 3) + 10 x copy + block index (as qc_run.py).

usage: python -B qf_run.py [--smoke] [--cpu] [--cfg main] [--prior C] [--block 4] [--ka] [--worlds Q0,Q1,step40:0.018]
                           [--nrep 3] [--nnull 24] [--no-without]
       -> qf_run_<cfg>_<prior>_b<block>[_smoke].json (worlds are merged into an existing file)
"""
import argparse
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--cfg", default="main")
ap.add_argument("--prior", default="C", choices=["C", "present"])
ap.add_argument("--block", default="4", choices=["4", "2"])
ap.add_argument("--ka", action="store_true")
ap.add_argument("--worlds", default="")
ap.add_argument("--nrep", type=int, default=3)
ap.add_argument("--nnull", type=int, default=24)
ap.add_argument("--no-without", action="store_true")
ARGS = ap.parse_args()
if ARGS.cpu:
    os.environ["QC_CPU"] = "1"
    os.environ["DP_CPU"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-10_solver_bookkeeping"))
sys.path.insert(0, os.path.join(PROBES, "2026-12-10_common_d_prior"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import qf_block as QF  # noqa: E402
import sb_solve as SB  # noqa: E402
import dp_prior as DP  # noqa: E402

QB = QF.QB
VW, M, ND, S2, SP, G = QB.VW, QB.M, QB.ND, QB.S2, QB.VW.SP, QB.VW.G
assert DP.SP is SP, "two copies of sp_prior"
T64, NU, NG, NPg, F64 = QB.T64, QB.NU, QB.NG, S2.NPg, QB.F64
SMOKE, TAG = M.SMOKE, M.TAG
SEED = 884000 if SMOKE else 20262201
DATA4 = os.path.join(HERE, "qf_data_z%s.npz" % TAG)
DATA2 = os.path.join(QF.QC, "qc_data_z%s.npz" % TAG)
INJ = 1e-3
WORLDS = [w for w in ARGS.worlds.split(",") if w]
JPATH = os.path.join(HERE, "qf_run_%s_%s_b%s%s.json" % (ARGS.cfg, ARGS.prior, ARGS.block, TAG))


def n(t):
    return [float(v) for v in (t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)).reshape(-1)]


def spec(name):
    """-> world index (seeds), shape (or None), amplitude, number of noisy copies."""
    if name == "Q0":
        return 0, None, 0.0, (1 if SMOKE else ARGS.nnull)
    if name in ("Q1", "Q2"):
        return int(name[1]), None, 0.0, 0
    shape, amp = name.split(":")
    QF.factor(QF.split_shape(shape)[0], 0.0, torch.ones(1), torch.ones(1))          # raises on an unknown shape
    return 3, shape, float(amp), (1 if SMOKE else ARGS.nrep)


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    ND.KSS_Z = VW.KSS
    SB.install_gn(VW)
    out = {"label": "probe, closed worlds; the charge rows in four classes; nothing here is a result", "smoke": SMOKE, "cfg": ARGS.cfg, "prior": ARGS.prior,
           "block": ARGS.block, "seed": SEED, "worlds": {}, "tests": {}}
    if os.path.exists(JPATH):
        old = json.load(open(JPATH, encoding="utf-8"))
        out["worlds"].update(old.get("worlds", {}))
        out["tests"].update(old.get("tests", {}))
    dump = lambda: json.dump(out, open(JPATH, "w", encoding="utf-8"), indent=1)
    W, T = out["worlds"], out["tests"]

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
    if ARGS.block == "4":
        cb = QF.ChargeBlock4(chz, DATA4, cfg=ARGS.cfg)
        per_class = cb.rows_per_class
    else:
        cb = QF.ChargeBlock2(chz, DATA2, tau_p=0.5)
        per_class = [int((cb.used % 2 == c).sum()) for c in (0, 1)]
    assert cb.nrow > 0, "no charge rows"
    P0 = S2.prior(ND.ELL)                                        # the present prior (sp_prior "wide")
    if ARGS.prior == "C":
        DP.LEVEL_FACTOR, DP.STEPS_OLD = 2.0, True
        P1 = DP.wide_d(ND.ELL)
    else:
        P1 = P0
    A = QB.readings33()
    zero = torch.zeros(NU, dtype=P0.dtype, device=P0.device)
    sd_prior = {}
    for lab, P in (("with", P1), ("without", P0)):
        sd_prior[lab] = torch.sqrt(torch.diagonal(A @ torch.linalg.solve(P, A.T)))
    out["rows"] = {"Z": [int(bz.nrow), int(bz.G)], "J": [int(bj.nrow), int(bj.G)], "charge": int(cb.nrow), "charge_per_class": per_class}
    out["prior_sd_of_the_common_d"] = {lab: float(sd_prior[lab][32]) for lab in sd_prior}
    log("blocks: Z %d phi rows / %d groups, J/psi %d / %d, charge rows %d (per class %s); cfg %s, prior %s; device %s   (%.0f s)"
        % (bz.nrow, bz.G, bj.nrow, bj.G, cb.nrow, per_class, ARGS.cfg, ARGS.prior, P0.device, time.time() - t0))
    dump()

    x_data = T64(np.load(os.path.join(VW.GT, "gt_fields%s.npz" % TAG))["main_n2p0"])
    eta_row = S2.ETA_ROW

    def truth_of(name):
        v = zero.clone()
        if name == "Q1":
            v[NG:2 * NG] = INJ
        elif name == "Q2":
            v[NG:2 * NG] = T64(np.repeat(np.where(np.abs(eta_row) < 1.2, INJ, -INJ), NPg))
        return v

    # ------------------------------------------------------------------ known answers that need no world
    if ARGS.ka and ARGS.block == "4":
        ch = chz
        MM = QB.M_MU * QB.M_MU
        xr = T64(np.random.default_rng(5).normal(0.0, 1e-3, NU))
        sl = slice(0, min(ch.n, 400000))
        with torch.no_grad():
            v = cb.vals(xr, sl)
            pt, _ = cb.muons(v, sl)
            ptll = cb.pair_pt(v, sl, pt)
            e1, e2 = torch.sqrt(pt[0] ** 2 * ch.ch_p[sl] ** 2 + MM), torch.sqrt(pt[1] ** 2 * ch.ch_n[sl] ** 2 + MM)
            pz = pt[0] * ch.sh_p[sl] + pt[1] * ch.sh_n[sl]
            m_id = torch.sqrt(torch.clamp((e1 + e2) ** 2 - pz ** 2 - ptll ** 2, min=0.0))
            worst = float(torch.max(torch.abs(m_id - ch.mass(v, sl))))
        T["KP0"] = {"largest_difference_GeV": worst, "mode": ch.mode, "pairs": int(sl.stop), "pass": bool(worst < 1e-8)}
        log("KP0: mass from (E, pz, the block's pair pT) against the chain's mass, largest difference %.2e GeV -> %s" % (worst, worst < 1e-8))
        xp = 0.5 * x_data
        v_o = zero.clone()
        v_o[NG:2 * NG] = 1.0
        sd_row = 1.0 / torch.sqrt(cb.w_r)
        cb.hold = True
        _, Jh, _, _ = cb.stats_and_jac(xp)
        cb.hold = False
        rel = float(torch.max(torch.abs((Jh @ v_o) / (2.0 / 45.0) - 1.0)))
        T["KP1"] = {"largest_relative_difference_from_2_over_45": rel, "rows": cb.nrow, "pass": bool(rel < 1e-6)}
        log("KP1: membership held, dR/dd of every row against 2/45: largest relative difference %.2e -> %s" % (rel, rel < 1e-6))
        del Jh
        _, Ja, _, _ = cb.stats_and_jac(xp)
        ad = Ja @ v_o
        h = 1e-5
        fd = (cb.stats(xp + h * v_o)["mean"] - cb.stats(xp - h * v_o)["mean"]) / (2.0 * h)
        err = torch.abs(ad - fd) * 1e-3
        line = torch.maximum(0.02 * torch.abs(ad) * 1e-3, 0.02 * sd_row)
        cls = torch.as_tensor(cb.used % QF.NCLS, device=ad.device)
        T["KP2"] = {"largest_error_over_line": float(torch.max(err / line)), "rows": cb.nrow,
                    "response_per_unit_d_over_2_45_by_class": {QF.CLASS_NAMES[c]: [float((ad[cls == c] * 22.5).min()), float((ad[cls == c] * 22.5).mean()), float((ad[cls == c] * 22.5).max())]
                                                                for c in range(QF.NCLS) if bool((cls == c).any())},
                    "pass": bool(torch.all(err <= line))}
        log("KP2: autograd against central difference (h 1e-5) for a common d, largest (difference / line) %.3f -> %s ; response / (2/45) by class (min mean max): %s"
            % (T["KP2"]["largest_error_over_line"], T["KP2"]["pass"], json.dumps({a: ["%.2f" % u for u in b] for a, b in T["KP2"]["response_per_unit_d_over_2_45_by_class"].items()})))
        del Ja
        if ARGS.cfg in ("main", "tauT0.5", "tauT2", "T10", "T14"):
            cb2 = QF.ChargeBlock2(chz, DATA2, tau_p=0.5)
            Sn, So = cb.sums(xp), cb2.sums(xp)
            mer = Sn[:2].reshape(2, 64, 2, 2).sum(dim=-1).reshape(2, 128)
            big = So[0] > 1.0
            r0 = float(torch.max(torch.abs(mer[0] - So[0])[big] / So[0][big]))
            r1 = float(torch.max(torch.abs(mer[1] - So[1])[big] / torch.abs(So[1])[big]))
            rR = float(torch.max(torch.abs(mer[1] / mer[0] - So[1] / So[0])[big]))
            T["KP3"] = {"largest_relative_difference_sum_wsc": r0, "largest_relative_difference_sum_wscq_as_written": r1,
                        "largest_absolute_difference_of_the_row_value": rR, "typical_row_error": float(sd_row.median()),
                        "pass": bool(r0 < 1e-12 and r1 < 1e-12)}
            log("KP3: merged over the pair-pT classes against the two-class block: sum wsc %.1e, sum wscq %.1e (relative), row value %.1e absolute (a row's error is about %.1e) -> %s"
                % (r0, r1, rR, T["KP3"]["typical_row_error"], T["KP3"]["pass"]))
            del cb2, Sn, So
        st = cb.stats(None)
        S0 = st["S0_all"].reshape(64, QF.NCLS).sum(dim=0)
        T["model_class_shares_at_the_bare_kernel"] = [float(v) for v in S0 / S0.sum()]
        log("model: share of the window per class at the bare kernel %s" % " ".join("%.4f" % v for v in T["model_class_shares_at_the_bare_kernel"]))
        dump()

    # ------------------------------------------------------------------ worlds
    def records():
        recs, SB.RECORDS[:] = list(SB.RECORDS), []
        ends = [r["end_point"]["full_step_in_posterior_errors"] for r in recs if "end_point" in r]
        return {"solves": len(recs), "iterations": [r["iterations_done"] for r in recs],
                "stopped_on_the_stop_line": [bool(r["stopped_on_the_stop_line"]) for r in recs],
                "solves_with_five_failed_before_the_last_iteration": [k for k, r in enumerate(recs) if any(i["all_five_trials_failed"] for i in r["iterations"][:-1])],
                "solves_with_five_failed_in_the_last_iteration": [k for k, r in enumerate(recs) if r["iterations"] and r["iterations"][-1]["all_five_trials_failed"]],
                "full_step_at_the_end_point_in_posterior_errors": ends, "largest_full_step_at_an_end_point": (max(ends) if ends else None),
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
            if (kk + 1) % 6 == 0:
                log("      %d of %d copies (%.0f s)" % (kk + 1, nrep, time.time() - t1))
        r["solver"] = records()
        log("   %-9s centre after %d + %d iterations ; chi2 Z %s J %s%s ; common d %+.4e +- %.3e (posterior / prior %.3f) ; largest end-point step %.4f   (%.0f s)"
            % (label, n1, n2, " ".join("%.1f" % v for v in parts[0]), " ".join("%.1f" % v for v in parts[1]),
               (" ; charge rows %.2f" % parts[2][0]) if len(parts) > 2 else "", r["centre"][32], r["sd_post"][32], r["rho"][32],
               r["solver"]["largest_full_step_at_an_end_point"] or float("nan"), time.time() - t1))
        del x0
        torch.cuda.empty_cache()
        return r

    for name in WORLDS:
        tw = time.time()
        widx, shape, amp, nrep = spec(name)
        truth = truth_of(name)
        log("world %s (shape %s, amplitude %g, %d copies)" % (name, shape, amp, nrep))
        for B in zj:
            B.truth_x = truth
        bz.shape, bz.eff_amp = (shape or "slope"), amp
        M.set_model(zj, M.MAIN, truth)
        d0 = VW.clean_rows(zj, False)
        bz.eff_amp = 0.0
        cb.shape, cb.eff_amp = (shape or "slope"), amp
        dq = cb.pseudo(truth)
        cb.eff_amp = 0.0
        w = {"truth": n(A @ truth), "shape": shape, "amplitude": amp, "charge_rows": cb.nrow}
        w["with"] = solve_set(zj + [cb], d0 + [dq], P1, sd_prior["with"], "with", nrep, SEED + 1000 * widx)
        w["with"]["X_centre"] = float(w["with"]["chi2"][2][0])
        w["with"]["X_copies"] = [float(r["chi2"][2][0]) for r in w["with"]["replicas"]]
        if not ARGS.no_without:
            w["without"] = solve_set(zj, d0, P0, sd_prior["without"], "without", 0, 0)
            mv = (np.array(w["with"]["centre"][:24]) - np.array(w["without"]["centre"][:24])) / np.array(w["without"]["sd_post"][:24])
            w["largest_move_of_scale_K_L_against_the_solve_without_in_posterior_errors"] = float(np.abs(mv).max())
        W[name] = w
        dump()
        torch.cuda.empty_cache()
        log("world %s done (%.0f s)" % (name, time.time() - tw))

    # ------------------------------------------------------------------ KP5: the driver against stored runs (two-class block)
    if ARGS.block == "2" and "slope:0.0315" in W and not SMOKE:
        b = W["slope:0.0315"]["with"]
        rel = lambda u, v: abs(u - v) / abs(v)
        early = b["solver"]["solves_with_five_failed_before_the_last_iteration"]
        if ARGS.prior == "present":
            ref = json.load(open(os.path.join(PROBES, "2026-12-10_charge_efficiency_shapes", "slope_0.0315", "qe_run.json"), encoding="utf-8"))
            d = {"faked_common_d": rel(b["centre"][32], ref["faked_common_d"]), "chi2_at_the_centre": rel(b["X_centre"], ref["chi2_charge_rows_at_the_centre"])}
            T["KP5a"] = {"relative_differences": d, "stored": [ref["faked_common_d"], ref["chi2_charge_rows_at_the_centre"]], "here": [b["centre"][32], b["X_centre"]],
                         "judged": bool(not early), "pass": (bool(max(d.values()) < 1e-6) if not early else None)}
            log("KP5a: " + json.dumps(T["KP5a"]))
        else:
            ref = json.load(open(os.path.join(PROBES, "2026-12-10_common_d_prior", "dp_run_x2lev.json"), encoding="utf-8"))["worlds"]["Q3"]["with"]
            d = {"faked_common_d": rel(b["centre"][32], ref["common_d"]["proposed"]), "chi2_at_the_centre": rel(b["X_centre"], ref["chi2"]["proposed"][2][0])}
            T["KP5b"] = {"relative_differences": d, "stored": [ref["common_d"]["proposed"], ref["chi2"]["proposed"][2][0]], "here": [b["centre"][32], b["X_centre"]],
                         "judged": bool(not early), "pass": (bool(max(d.values()) < 1e-6) if not early else None)}
            log("KP5b: " + json.dumps(T["KP5b"]))
    out["wall_s"] = time.time() - t0
    dump()
    log("tests: " + json.dumps(T))
    log("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
