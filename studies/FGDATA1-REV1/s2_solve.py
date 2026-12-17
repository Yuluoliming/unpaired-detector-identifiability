# -*- coding: utf-8 -*-
"""FGDATA1-REV1, step S2 (GPU): the field solves of 8.5 on the data, the alarm of 8.8, and the posterior draws of 8.7.

Stages (REV_STAGES, comma separated, run in this order in one process; each writes its part and is skipped if done):
  ka6       prior (C) (8.8): width of a constant common to all of O; elements outside the O block unchanged
  ka5       my charge-row block (rev_charge.py) against the existing ChargeBlock4 (probes/2026-12-10_charge_rows_four_classes),
            main configuration, at x = None and at x = main_n2p0 of gt_fields.npz (cross-check of the implementation)
  fallback  the solution without charge rows, present prior (8.8: the one taken after an alarm); KA3 against
            gt_fields.npz main_n2p0 and gt_run.json main_n2.0; KA4 (valve)
  main      the main configuration: mass rows (8.4) + 209 charge rows (8.8, four classes) under prior (C); X_data; KA4
  controls  the same with the charge rows of P25, T10, T14 (8.8: reported beside, not judged)
  verdict   8.8: X <= 266.2870 -> the main solution is active, report the common d and the 8 phi-averages of O;
            X > line -> "the model is not enough": d and the 8 withheld, the no-charge-row solution is active
  draws     8.7: 20 draws of the fields from N(x_hat, H^-1) at the active solution (seed 20263101; smoke 885501)
Procedure of every solve (8.5, as the data procedure of gt_run.py): pass 1 with the rows of the kernel's own random part
(chains pointed at None), pass 2 with the rows at the pass-1 solution; each pass starts from zero; Gauss-Newton of
rev_solver.py (cap 60, stop 1e-3, bookkeeping); window 2 sigma68; Z same-sign factor 1.75; Z data under the rule
('_glob'), J/psi data under the rule ('_rule'); the Z model times the Z pass map; direction term 'all', split on.
usage: [NC_SMOKE=1] REV_STAGES=ka6,ka5,fallback,main,controls,verdict,draws python -B s2_solve.py
"""
import json
import os
import time

import numpy as np
import torch

import rev_env as E
import rev_charge as RC
import rev_solver as RS

ND, S2, M = E.ND, E.S2, E.M
HERE, TAG, SMOKE = E.HERE, E.TAG, E.SMOKE
CPU = RS.CPU
STAGES = [s for s in os.environ.get("REV_STAGES", "ka6,ka5,fallback,main,controls,verdict,draws").split(",") if s]
OUT_JSON = os.path.join(HERE, "S2_solve%s.json" % TAG)
OUT_FIELDS = os.path.join(HERE, "S2_fields%s.npz" % TAG)
DATA_NPZ = os.path.join(HERE, "S1_qdata_data.npz")
SEED = 885501 if SMOKE else 20263101
NDRAW = 2 if SMOKE else 20
GT_FIELDS = os.path.join(E.GT, "gt_fields.npz")
GT_RUN = os.path.join(E.GT, "gt_run.json")


def log(s):
    print("%s %s" % (time.strftime("%H:%M:%S"), s), flush=True)


def gpu_mem():
    if E.DEV.type != "cuda":
        return None
    return {"allocated_GiB": torch.cuda.memory_allocated() / 2 ** 30, "peak_GiB": torch.cuda.max_memory_allocated() / 2 ** 30}


def load_out():
    out = json.load(open(OUT_JSON, encoding="utf-8")) if os.path.exists(OUT_JSON) else {}
    fields = dict(np.load(OUT_FIELDS)) if os.path.exists(OUT_FIELDS) else {}
    return out, fields


def save(out, fields):
    json.dump(out, open(OUT_JSON, "w", encoding="utf-8"), indent=1, default=float)
    np.savez(OUT_FIELDS, **fields)


def mass_blocks(chz, chj):
    blocks = [ND.BlockD("Z", chain=chz, var="_glob"), ND.BlockD("J", chain=chj, var="_rule")]
    data = [blocks[0].data(E.WI, kss=E.KSS), blocks[1].data(E.WI)]
    return blocks, data


def summary(x, H_L, P, A216, Ad):
    """Readings at x: 216 of 8.5, the 48 functionals, the d readings of 8.8; posterior sd from H^-1, prior sd from P^-1."""
    L = H_L
    xc = RS.cpu(x)
    Pc = torch.linalg.cholesky(P)
    res = {}
    for name, A in (("readings_216", A216), ("functionals_48", RS.functionals()), ("d_readings", Ad)):
        est = A @ xc
        sd = torch.sqrt(torch.diagonal(A @ torch.cholesky_solve(A.T.contiguous(), L)))
        sd0 = torch.sqrt(torch.diagonal(A @ torch.cholesky_solve(A.T.contiguous(), Pc)))
        res[name] = {"est": est.tolist(), "sd": sd.tolist(), "prior_sd": sd0.tolist(), "rho": (sd / sd0).tolist()}
    return res


def tier(r):
    return "fixed by the data" if r <= 0.316 else ("partly" if r < 0.949 else "back to the prior")


def two_passes(name, chz, chj, P, cfg, A216, Ad):
    """One solve of the data procedure.  cfg: charge-row configuration or None.  -> (summary dict, x, H, L, blocks, data)."""
    t0 = time.time()
    chains = (chz, chj)
    for ch in chains:
        ch.point(None)
    cb = RC.ChargeRows(chz, DATA_NPZ, cfg) if cfg is not None else None
    cextra = ([cb], [cb.data()]) if cb is not None else ([], [])

    def blocks_now():
        mb, md = mass_blocks(chz, chj)
        return mb + cextra[0], md + cextra[1]

    blocks, data = blocks_now()
    log("%s pass 1: rows Z %d (%d groups), J %d (%d groups)%s" % (name, blocks[0].nrow, blocks[0].G, blocks[1].nrow, blocks[1].G,
                                                                  "" if cb is None else ", charge rows %d %s" % (cb.nrow, cb.rows_per_class)))
    x1, p1, r1 = RS.solve(blocks, data, P, log=log)
    moved = [ch.point(x1) for ch in chains]
    del blocks, data
    torch.cuda.empty_cache() if E.DEV.type == "cuda" else None
    blocks, data = blocks_now()
    log("%s pass 2: rows Z %d (%d groups), J %d (%d groups); pairs whose row changed %s" % (name, blocks[0].nrow, blocks[0].G, blocks[1].nrow, blocks[1].G, moved))
    x, p2, r2 = RS.solve(blocks, data, P, log=log)
    parts = [B.chi2(B.stats(x), d) for B, d in zip(blocks, data)]
    ep, H, L = RS.end_point(blocks, data, x, P, A216)
    s = {"pass_1": {"solver": r1, "chi2": p1, "pairs_whose_row_changed_before_pass_2": moved},
         "solver": r2, "chi2_as_the_solver_left_it": p2, "chi2": parts, "end_point": ep,
         "rows": {"Z": [blocks[0].nrow, blocks[0].G, data[0]["info"]["groups_used"]], "J": [blocks[1].nrow, blocks[1].G, data[1]["info"]["groups_used"]]},
         "chi2_blocks_named": {"Z phi rows": parts[0][0], "Z group means": parts[0][1], "Z group variances": parts[0][2],
                               "J phi rows": parts[1][0], "J group means": parts[1][1], "J group variances": parts[1][2]},
         "prior_term": float(RS.cpu(x) @ (P @ RS.cpu(x))), "seconds": time.time() - t0, "gpu": gpu_mem()}
    if cb is not None:
        st = cb.stats(x)
        s["charge"] = {"cfg": cb.cfg, "P": cb.P, "tau_P": cb.tP, "T": cb.T, "tau_T": cb.tT, "rows": cb.nrow, "rows_per_class": cb.rows_per_class,
                       "X": parts[2][0], "used_rows": cb.used.tolist(), "rows_detail": cb.contributions(st, data[2])}
    s.update(summary(x, L, P, A216, Ad))
    log("%s: done in %.0f s; chi2 %s ; end point %.4f posterior errors%s" % (name, time.time() - t0, json.dumps(s["chi2_blocks_named"]),
                                                                           ep["full_step_in_posterior_errors"], "" if cb is None else " ; X = %.3f" % s["charge"]["X"]))
    return s, x, H, L, blocks, data, x1


def main():
    t0 = time.time()
    out, fields = load_out()
    out.setdefault("label", "FGDATA1-REV1 S2: field solves on the data, charge rows, alarm (clean-room second implementation)")
    out.setdefault("smoke", SMOKE)
    out.setdefault("known_answers", {})
    K = out["known_answers"]
    A216, Ad = RS.cpu(E.readings216()), RS.cpu(E.readings_d())
    need_chains = any(s in STAGES for s in ("rows", "ka5", "fallback", "main", "controls", "draws"))
    chz = chj = None
    if need_chains:
        log("building the chains (%s pools)" % ("smoke" if SMOKE else "full"))
        chz, chj, pw = E.build_chains()
        out["z_pass_weight"] = {"pairs": int(pw.size), "mean": float(pw.mean()), "min": float(pw.min()), "max": float(pw.max())}
        out["chains"] = {"Z_pairs": int(chz.n), "J_pairs": int(chj.n), "gpu": gpu_mem()}
        log("chains: Z %d pairs, J %d pairs ; %s" % (chz.n, chj.n, json.dumps(gpu_mem())))
    Pp, Pc = None, None

    if "rows" in STAGES:
        # S1_qdata.json: the data side (S1_qdata_data.json) and the rows entering (data S1 >= 400 and model n_eff >= 400 at
        # the kernel's own random part, x = None), per configuration
        d1 = json.load(open(os.path.join(HERE, "S1_qdata_data.json"), encoding="utf-8"))
        q = {"label": "FGDATA1-REV1 S1: Z charge rows of 8.8 on the Run2012B+C data (four classes) and the three boundary controls",
             "smoke_model_pools": SMOKE, "data_side": d1, "configurations": {}}
        for cfg in ("main", "P25", "T10", "T14"):
            cb = RC.ChargeRows(chz, DATA_NPZ, cfg)
            st = cb.stats(None)
            P_, tP, T_, tT = E.CHARGE_CFG[cfg]
            q["configurations"][cfg] = {"soft_muon_boundary_GeV": P_, "tau_P": tP, "pair_pT_boundary_GeV": T_, "tau_T": tT,
                                        "rows": cb.nrow, "rows_per_class": cb.rows_per_class, "class_names": ["soft>=P, pair<T", "soft>=P, pair>=T", "soft<P, pair<T", "soft<P, pair>=T"],
                                        "rows_detail_at_x_None": cb.contributions(st, cb.data()),
                                        "rows_dropped_data_ok_model_short": int(((cb.S1d >= E.MIN_N) & (cb.neff_m_all < E.MIN_N)).sum()),
                                        "sum_S1_used": float(cb.S1d[cb.used].sum()), "sum_S1_all": float(np.nansum(cb.S1d))}
            log("rows %s: %d rows %s" % (cfg, cb.nrow, cb.rows_per_class))
            del cb
        json.dump(q, open(os.path.join(HERE, "S1_qdata%s.json" % TAG), "w", encoding="utf-8"), indent=1, default=float)

    if "ka6" in STAGES and "KA6" not in K:
        Pp, Pc = RS.cpu(E.prior("present")), RS.cpu(E.prior("C"))
        O = slice(E.NG, 2 * E.NG)
        v = torch.zeros(E.NU, dtype=E.F64)
        v[O] = 1.0
        w = float(1.0 / torch.sqrt(v @ (Pc @ v)))
        same = bool(torch.equal(Pc[:E.NG], Pp[:E.NG]) and torch.equal(Pc[2 * E.NG:], Pp[2 * E.NG:]) and torch.equal(Pc[O, :E.NG], Pp[O, :E.NG]) and torch.equal(Pc[O, 2 * E.NG:], Pp[O, 2 * E.NG:]))
        K["KA6"] = {"width_of_a_constant_common_to_all_of_O": w, "line": [1.99e-3, 0.01], "outside_the_O_block_identical": same,
                    "pass": bool(abs(w / 1.99e-3 - 1.0) <= 0.01 and same)}
        log("KA6 %s" % json.dumps(K["KA6"]))
        save(out, fields)

    if "ka5" in STAGES and "KA5" not in K:
        import importlib
        import sys
        sys.path.insert(0, os.path.join(E.PROBES, "2026-12-10_charge_rows_four_classes"))
        QF = importlib.import_module("qf_block")
        ref = QF.ChargeBlock4(chz, os.path.join(E.PROBES, "2026-12-10_charge_rows_four_classes", "qf_data_z.npz"), "main")
        mine = RC.ChargeRows(chz, DATA_NPZ, "main")
        xg = E.T64(np.load(GT_FIELDS)["main_n2p0"])
        res = {"used_rows_identical": bool(np.array_equal(ref.used, mine.used)), "rows_per_class": mine.rows_per_class, "rows": mine.nrow,
               "var_m_largest_relative_difference": float(np.max(np.abs(ref.var_m_all[ref.used] - mine.var_m_all[mine.used]) / np.abs(ref.var_m_all[ref.used])))}
        for lab, x in (("x_None", None), ("x_main_n2p0", xg)):
            if x is None:
                a, b = ref.stats(None)["mean"].cpu().numpy(), mine.stats(None)["mean"].cpu().numpy()
                res[lab] = {"mean_largest_difference_in_row_errors": float(np.max(np.abs(a - b) * np.sqrt(mine.w_r_np)))}
            else:
                sa, Ja, _, _ = ref.stats_and_jac(x)
                sb, Jb, _, _ = mine.stats_and_jac(x)
                res[lab] = {"mean_largest_difference_in_row_errors": float(np.max(np.abs(sa["mean"].cpu().numpy() - sb["mean"].cpu().numpy()) * np.sqrt(mine.w_r_np))),
                            "jacobian_largest_difference_over_largest_element": float(torch.max(torch.abs(Ja - Jb)) / torch.max(torch.abs(Jb)))}
                del Ja, Jb
        ok = res["used_rows_identical"] and res["var_m_largest_relative_difference"] <= 1e-9 and all(res[l]["mean_largest_difference_in_row_errors"] <= 1e-6 for l in ("x_None", "x_main_n2p0")) \
            and res["x_main_n2p0"]["jacobian_largest_difference_over_largest_element"] <= 1e-8
        if not SMOKE:
            ok = ok and mine.nrow == 209 and mine.rows_per_class == [52, 51, 42, 64]
        res["pass"] = bool(ok)
        K["KA5"] = res
        del ref, mine
        log("KA5 %s" % json.dumps(res))
        save(out, fields)

    sols = out.setdefault("solutions", {})
    keep = {}
    if "fallback" in STAGES and "fallback" not in sols:
        Pp = RS.cpu(E.prior("present")) if Pp is None else Pp
        s, x, H, L, blocks, data, x1 = two_passes("fallback (no charge rows, present prior)", chz, chj, Pp, None, A216, Ad)
        fields["fallback_pass1"] = x1.cpu().numpy()
        s["prior"] = "present (sp_prior wide)"
        sols["fallback"], fields["fallback"] = s, x.cpu().numpy()
        keep["fallback"] = (x, H, L)
        # KA3
        if not SMOKE:
            xg = torch.as_tensor(np.load(GT_FIELDS)["main_n2p0"], dtype=E.F64)
            sd = torch.tensor(s["readings_216"]["sd"], dtype=E.F64)
            dev = float(torch.max(torch.abs(A216 @ RS.cpu(x) - A216 @ xg) / sd))
            gr = json.load(open(GT_RUN, encoding="utf-8"))["runs"]["main_n2.0"]["chi2"]
            mine = [s["chi2"][0], s["chi2"][1]]
            rel = float(max(abs(a - b) / abs(b) for u, v in zip(mine, gr) for a, b in zip(u, v)))
            its = [s["pass_1"]["solver"]["iterations_done"], s["solver"]["iterations_done"]]
            K["KA3"] = {"a_readings_216_largest_difference_in_posterior_errors": dev, "a_line": 1e-3, "b_chi2_six_blocks_largest_relative_difference": rel,
                        "b_line": 1e-6, "b_reference": gr, "c_iterations": its, "c_line": [13, 11],
                        "pass": bool(dev <= 1e-3 and rel <= 1e-6 and its == [13, 11])}
            log("KA3 %s" % json.dumps(K["KA3"]))
        K.setdefault("KA4", {})["fallback"] = {"full_step_in_posterior_errors": s["end_point"]["full_step_in_posterior_errors"], "line": E.VALVE,
                                               "pass": s["end_point"]["usable_as_a_reading"]}
        del blocks, data
        save(out, fields)

    if "main" in STAGES and "main" not in sols:
        Pc = RS.cpu(E.prior("C")) if Pc is None else Pc
        s, x, H, L, blocks, data, x1 = two_passes("main (charge rows main, prior C)", chz, chj, Pc, "main", A216, Ad)
        fields["main_pass1"] = x1.cpu().numpy()
        s["prior"] = "(C) of 8.8"
        sols["main"], fields["main"] = s, x.cpu().numpy()
        keep["main"] = (x, H, L)
        K.setdefault("KA4", {})["main"] = {"full_step_in_posterior_errors": s["end_point"]["full_step_in_posterior_errors"], "line": E.VALVE,
                                           "pass": s["end_point"]["usable_as_a_reading"]}
        del blocks, data
        save(out, fields)

    if "controls" in STAGES:
        Pc = RS.cpu(E.prior("C")) if Pc is None else Pc
        for cfg in ("P25", "T10", "T14"):
            if cfg in sols:
                continue
            s, x, H, L, blocks, data, x1 = two_passes("control %s (prior C)" % cfg, chz, chj, Pc, cfg, A216, Ad)
            fields[cfg + "_pass1"] = x1.cpu().numpy()
            s["prior"] = "(C) of 8.8"
            sols[cfg], fields[cfg] = s, x.cpu().numpy()
            del blocks, data, H, L, x
            save(out, fields)

    if "verdict" in STAGES and "main" in sols and "fallback" in sols:
        X = sols["main"]["charge"]["X"]
        alarm = bool(X > E.ALARM_LINE)
        rows = sorted(sols["main"]["charge"]["rows_detail"], key=lambda r: -r["chi2"])
        v = {"X_data": X, "line": E.ALARM_LINE, "alarm": alarm, "verdict": "the model is not enough (X above the line)" if alarm else "X at or below the line",
             "active_solution": "fallback" if alarm else "main", "top10_charge_rows": rows[:10],
             "controls_X": {c: sols[c]["charge"]["X"] for c in ("P25", "T10", "T14") if c in sols},
             "end_point_of_the_active_solution": sols["fallback" if alarm else "main"]["end_point"]["full_step_in_posterior_errors"],
             "cap_hits": {n: [sols[n]["pass_1"]["solver"]["hit_the_cap"], sols[n]["solver"]["hit_the_cap"]] for n in sols},
             "iterations": {n: [sols[n]["pass_1"]["solver"]["iterations_done"], sols[n]["solver"]["iterations_done"]] for n in sols}}
        dr = sols["main"]["d_readings"]
        if not alarm:
            sd_d = dr["sd"][8]
            v["common_d"] = {"value": dr["est"][8], "posterior_error": sd_d, "prior_sd": dr["prior_sd"][8], "rho": dr["rho"][8], "tier": tier(dr["rho"][8]),
                             "efficiency_row": E.D_EFF_ROW, "total": float(np.hypot(sd_d, E.D_EFF_ROW)),
                             "within_the_line_1e-3": bool(np.hypot(sd_d, E.D_EFF_ROW) <= E.D_LINE)}
            v["O_phi_average_per_eta_bin"] = [{"eta_bin": b, "value": dr["est"][b], "posterior_error": dr["sd"][b], "rho": dr["rho"][b], "tier": tier(dr["rho"][b])} for b in range(8)]
            v["controls_d"] = {c: {"common_d": sols[c]["d_readings"]["est"][8], "posterior_error": sols[c]["d_readings"]["sd"][8]} for c in ("P25", "T10", "T14") if c in sols}
        else:
            v["common_d"] = "withheld (alarm)"
            v["O_phi_average_per_eta_bin"] = "withheld (alarm)"
        act = sols[v["active_solution"]]
        r = act["readings_216"]
        v["active_readings"] = {"common_scale_1e-3": [1e3 * act["d_readings"]["est"][9], 1e3 * act["d_readings"]["sd"][9]],
                                "scale_per_eta_bin_1e-3": [1e3 * a for a in r["est"][0:8]], "K_per_eta_bin": r["est"][8:16], "L_per_eta_bin_MeV": [1e3 * a for a in r["est"][16:24]],
                                "K_inner_four_mean": float(np.mean(r["est"][10:14])),
                                "tiers_216": {t: int(sum(tier(q) == t for q in r["rho"])) for t in ("fixed by the data", "partly", "back to the prior")}}
        out["verdict"] = v
        log("verdict: X = %.3f, line %.4f, alarm %s, active %s" % (X, E.ALARM_LINE, alarm, v["active_solution"]))
        save(out, fields)

    if "draws" in STAGES and "verdict" in out:
        act = out["verdict"]["active_solution"]
        if act in keep:
            x, H, L = keep[act]
        else:                                                   # recompute H at the stored active solution (rows of pass 2)
            P = RS.cpu(E.prior("present" if act == "fallback" else "C"))
            x = E.T64(fields[act])
            for ch in (chz, chj):
                ch.point(E.T64(fields[act + "_pass1"]))
            blocks, data = mass_blocks(chz, chj)
            if act == "main":
                cb = RC.ChargeRows(chz, DATA_NPZ, "main")
                blocks.append(cb)
                data.append(cb.data())
            ep, H, L = RS.end_point(blocks, data, x, P, A216)
            out["draws_recomputed_end_point"] = ep
            del blocks, data
        g = torch.Generator().manual_seed(SEED)
        Z = torch.randn((NDRAW, E.NU), generator=g, dtype=E.F64)
        D = torch.linalg.solve_triangular(L.T, Z.T, upper=True).T          # cov(D) = (L L^T)^-1 = H^-1
        q = torch.einsum("ij,jk,ik->i", D, H, D)
        zz = (Z * Z).sum(dim=1)
        rel = float(torch.max(torch.abs(q - zz) / zz))
        K["KA7"] = {"largest_relative_difference_dHd_vs_zz": rel, "line": 1e-9, "pass": bool(rel <= 1e-9)}
        xc = RS.cpu(x)
        dr = {"central": xc.numpy()}
        for i in range(NDRAW):
            dr["draw%02d" % i] = (xc + D[i]).numpy()
        np.savez(os.path.join(HERE, "S9_fields%s.npz" % TAG), **dr)
        out["draws"] = {"active_solution": act, "seed": SEED, "n": NDRAW, "file": "S9_fields%s.npz" % TAG}
        log("KA7 %s ; draws written" % json.dumps(K["KA7"]))
        save(out, fields)
    out["wall_s_last_call"] = time.time() - t0
    save(out, fields)
    log("S2 stages %s done in %.0f s" % (STAGES, time.time() - t0))


if __name__ == "__main__":
    main()
