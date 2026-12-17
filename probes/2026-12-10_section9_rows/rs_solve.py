# -*- coding: utf-8 -*-
"""Variants of the main two-pass solve for the rows of section 9 that were still empty (probe; GPU; data readings are
not results).  One implementation (Fable), no second implementation.

What it is.  The loop of probes/2026-12-10_solver_bookkeeping/sb_run.py (the stored solve 'main_n2.0' of gt_run.py with
the solver of sb_solve.py: every iteration recorded, the full step at the end point reported, valve 0.05 posterior
errors; Ziqing 2026-12-10, item 11) with three things a variant may change:
    zvar, jvar   the data rows of the Z and of the J/psi block (files nd_data_Z<zvar>.npz, nd_data_J<jvar>.npz)
    jfac         a per-pair factor on the J/psi model's weight (cache order)
Everything else is the main configuration of 2026-12-09: window 2 sigma_68, same-sign factor 1.75, pass weights on,
direction term written in, the scale's own prior, mass rows only (no charge rows: no charge-signed quantity of the
data is formed here).
Besides the 48 functionals of the solver's summary, the 216 readings of section 8.5 and their posterior errors are
stored for every run (from the H the solver returns).

Variants (RS_RUNS, comma separated):
    main            nothing changed                          -> known answer KR1
    swnorm, swindex, swcurv, swindexminus
                    J/psi spectrum weight moved one sigma (../2026-12-10_row_jpsi_spectrum_weight/sw_factors.npz)
    evg2, evz, evj  data rows of the neighbour selection "exactly two good muons, any number of others" for both
                    resonances, for the Z only, for the J/psi only (nd_data_Z_glob_g2.npz, nd_data_J_rule_g2.npz)

Known answer (written 2026-12-10 before any run)
  KR1  'main' reproduces 'main_n2.0' of ../2026-12-10_solver_bookkeeping/sb_run<TAG>.json: the 48 estimates within
       1e-6 of the stored posterior errors, the same number of iterations in both passes.  Smoke pools first, then the
       full pools (every row rests on this driver).
The rows' own known answers and predictions are in the DESIGN.md of each row's folder.

usage: [NC_SMOKE=1] RS_RUNS=main,swindex,... python -B rs_solve.py   -> rs_run<TAG>.json, rs_fields<TAG>.npz (merged over calls)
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
SWD = os.path.join(PROBES, "2026-12-10_row_jpsi_spectrum_weight")
for _p in (SBD, GT, os.path.join(PROBES, "2026-12-09_field_validation_sandbox")):
    sys.path.insert(0, _p)
import gt_run as GR  # noqa: E402
import sb_solve as SB  # noqa: E402

M, FF, ND, SP, G = GR.M, GR.FF, GR.ND, GR.SP, GR.G
S2 = ND.S2
DA = FF.DA
T64, SMOKE, TAG, ITERS = GR.T64, GR.SMOKE, GR.TAG, GR.ITERS
E, SD = GR.E, GR.SD
VARIANTS = {"main": {},
            "swnorm": {"jfac": ("norm", 1)}, "swindex": {"jfac": ("index", 1)}, "swcurv": {"jfac": ("curv", 1)}, "swindexminus": {"jfac": ("index", -1)},
            "evg2": {"zvar": "_glob_g2", "jvar": "_rule_g2"}, "evz": {"zvar": "_glob_g2"}, "evj": {"jvar": "_rule_g2"}}
RUNS = [r for r in os.environ.get("RS_RUNS", "main").split(",") if r]
LAST = {}


def brief(rec):
    its = rec["iterations"]
    return "%d iterations%s" % (len(its), "" if rec["iterations_with_all_five_trials_failed"] == 0 else " ; five trials failed in iteration(s) %s"
                                % ",".join(str(k + 1) for k, i in enumerate(its) if i["all_five_trials_failed"]))


def main():
    for r in RUNS:
        if r not in VARIANTS:
            raise SystemExit("unknown run %s" % r)
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    out = {"label": "probe; variants of the main solve for the rows of section 9; data readings are not results", "smoke": SMOKE, "valve": SB.VALVE, "runs": {}}
    jpath, fpath = os.path.join(HERE, "rs_run%s.json" % TAG), os.path.join(HERE, "rs_fields%s.npz" % TAG)
    Rn, fields = out["runs"], {}
    if os.path.exists(jpath) and os.path.exists(fpath):                      # earlier calls: keep their runs
        old = json.load(open(jpath, encoding="utf-8"))
        Rn.update(old["runs"])
        out["tests"] = old.get("tests", {})
        if "windows_added" in old:
            out["windows_added"] = old["windows_added"]
        with np.load(fpath) as z:
            fields.update({n: z[n] for n in z.files})
    T = out.setdefault("tests", {})
    dump = lambda: json.dump(out, open(jpath, "w", encoding="utf-8"), indent=1)

    maps = M.load_map()
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    chains = (chz, chj)
    k = DA.model_kinematics(ND.NJ.RES["Z"]["cache"])
    pw = G.pair_pass(G.load_map(os.path.join(GT, "gt_pass_map.npz")), k["ptp"], k["ep"], k["ptn"], k["en"])
    chz.w = chz.w.clone() * T64(pw)                                           # the pass weight of the rule: on in every variant
    wj = chj.w.clone()
    SP.install("wide")
    SB.install(S2)
    solver = S2.solve
    A216 = SB.readings216()

    def spy(blocks, data, ell, **kw):
        res = solver(blocks, data, ell, **kw)
        x, H = res[0], res[3]
        chol = torch.linalg.cholesky(H)
        X = torch.cholesky_solve(A216.T.contiguous(), chol)
        LAST["est216"] = [float(v) for v in (A216 @ x).cpu().numpy()]
        LAST["sd216"] = [float(v) for v in torch.sqrt(torch.diagonal(A216 @ X)).cpu().numpy()]
        del chol, X
        return res

    S2.solve = spy
    out["device"] = str(T64(np.zeros(1)).device)
    sw = None

    def fill_windows(B, res, var, tag):
        """Half-widths for groups that nd_windows.npz does not have (amendment of 2026-12-10, see the event-selection row's
        DESIGN.md).  The stored table was built for the groups of the 12-03 data; a larger data sample makes a few more
        groups valid.  Their half-widths are computed by the procedure of nd_step2.stage_windows (the model's central
        68.27 % of the mass in the frozen window, per group, times 1.5 / 2 / 2.5, rounded, capped at the frozen window).
        Groups that have an entry keep it unchanged."""
        have = np.isfinite(B.hw_key[:, B.gkey]).all(axis=0)
        if have.all():
            return
        ch = B.ch
        ms, ws, gs = [], [], []
        with torch.no_grad():
            for sl in B.chunks():
                m = ch.mass(None, sl)
                ok = (B.gid[sl] >= 0) & (m >= B.lo) & (m < B.hi)
                ms.append(m[ok].cpu().numpy())
                ws.append(ch.w[sl][ok].cpu().numpy())
                gs.append(B.gid[sl][ok].cpu().numpy())
        m, w, g = np.concatenate(ms), np.concatenate(ws), np.concatenate(gs)
        o = np.lexsort((m, g))
        m, w, g = m[o], w[o], g[o]
        cw = np.cumsum(w)
        start = np.searchsorted(g, np.arange(B.G), side="left")
        end = np.searchsorted(g, np.arange(B.G), side="right")
        base = np.where(start > 0, cw[np.maximum(start - 1, 0)], 0.0)
        tot = cw[end - 1] - base
        frac = (cw - base[g]) / tot[g]
        q = lambda pr: m[np.minimum(np.searchsorted(g + np.minimum(frac, 1.0 - 1e-12), np.arange(B.G) + pr), m.size - 1)]
        s68 = 0.5 * (q(0.84135) - q(0.15865))
        hw = np.minimum(np.round(np.outer(ND.NSIG, s68), ND.ROUND[res]), 0.5 * (B.hi - B.lo))
        old = B.hw_key[:, B.gkey]
        rel = np.abs(hw[1, have] / old[1, have] - 1.0)
        full = B.hw_key.copy()
        full[:, B.gkey[~have]] = hw[:, ~have]
        B.hw_key = full
        rec = {"groups": int(B.G), "groups_without_a_stored_window": int((~have).sum()), "their_keys": [int(k) for k in B.gkey[~have]],
               "their_half_widths_2_sigma68": [float(v) for v in hw[1, ~have]], "their_model_weight_in_the_frozen_window": [float(v) for v in tot[~have]],
               "on_the_groups_with_a_stored_window_the_procedure_here_differs_by": {"median": float(np.median(rel)), "largest": float(rel.max())}}
        out.setdefault("windows_added", {})[tag + ":" + res + var] = rec
        log("   %s%s: %d of %d groups had no stored window; half-widths added (2 sigma68: %s GeV); on the others this procedure differs from the table by %.3f (median) to %.3f"
            % (res, var, rec["groups_without_a_stored_window"], B.G, " ".join("%.4g" % v for v in hw[1, ~have][:12]), np.median(rel), rel.max()))

    def solve(tag, zvar, jvar):
        blocks = [ND.BlockD("Z", chain=chz, var=zvar), ND.BlockD("J", chain=chj, var=jvar)]
        fill_windows(blocks[0], "Z", zvar, tag)
        fill_windows(blocks[1], "J", jvar, tag)
        data = [blocks[0].data(2, kss=GR.KSS_RULE), blocks[1].data(2)]
        x, s = ND.run(blocks, data, tag, log, iters=ITERS)
        s["solver"] = SB.RECORDS.pop()
        assert not SB.RECORDS
        s["est216"], s["sd216"] = LAST.pop("est216"), LAST.pop("sd216")
        s["J"] = FF.reading(blocks[1], x, data[1])
        s["rows"] = [[int(B.nrow), int(B.G)] for B in blocks]
        del blocks, data
        torch.cuda.empty_cache()
        return x, s

    for name in RUNS:
        v = VARIANTS[name]
        zvar, jvar = v.get("zvar", "_glob"), v.get("jvar", "_rule")
        if "jfac" in v:
            if sw is None:
                sw = np.load(os.path.join(SWD, "sw_factors%s.npz" % TAG))
            f = np.asarray(sw["fac_" + v["jfac"][0]], dtype=np.float64)
            if f.size != int(wj.numel()):
                raise SystemExit("the factors (%d) are not those of this cache (%d pairs)" % (f.size, int(wj.numel())))
            chj.w = wj * T64(f if v["jfac"][1] > 0 else 1.0 / f)
        else:
            chj.w = wj
        for ch in chains:
            ch.mode = M.MAIN
            ch.set_split(True)
            ch.point(None)
        xa, sa = solve(name + " pass 1", zvar, jvar)
        moved = [ch.point(xa) for ch in chains]
        del xa
        x, s = solve(name, zvar, jvar)
        s["pass_1"] = {"est": sa["est"], "chi2": sa["chi2"], "solver": sa["solver"], "pairs_whose_row_changed_before_pass_2": moved,
                       "largest_move_in_posterior_errors": float(np.max(np.abs(E(s) - E(sa)) / SD(s)))}
        s["config"] = {"window": ND.WNAME[2], "z_data": zvar, "j_data": jvar, "same_sign_factor": GR.KSS_RULE, "pass_weight": True, "j_weight_factor": v.get("jfac")}
        Rn[name], fields[name] = s, x.cpu().numpy()
        del x
        torch.cuda.empty_cache()
        e = s["solver"]["end_point"]
        log("   " + GR.line(name, s))
        log("   %s: pass 1 %s | pass 2 %s | full step at the end point %.4f posterior errors -> %s   (%.0f s)"
            % (name, brief(sa["solver"]), brief(s["solver"]), e["full_step_in_posterior_errors"], "usable" if e["usable_as_a_reading"] else "NOT USABLE AS A READING", time.time() - t0))
        if name == "main":
            ref = json.load(open(os.path.join(SBD, "sb_run%s.json" % TAG), encoding="utf-8"))["runs"]["main_n2.0"]
            d = float(np.max(np.abs(E(s)[:48] - E(ref)[:48]) / SD(ref)[:48]))
            its = [len(sa["solver"]["iterations"]), len(s["solver"]["iterations"])]
            its_ref = [len(ref["pass_1"]["solver"]["iterations"]), len(ref["solver"]["iterations"])]
            T["KR1" + ("_smoke" if SMOKE else "")] = {"largest_difference_in_posterior_errors": d, "iterations": its, "iterations_of_the_record": its_ref, "pass": bool(d < 1e-6 and its == its_ref)}
            log("KR1: " + json.dumps(T["KR1" + ("_smoke" if SMOKE else "")]))
        dump()
        np.savez(fpath, **fields)
    out["wall_s"] = time.time() - t0
    dump()
    log("done: %s   (%.0f s)" % (", ".join(RUNS), time.time() - t0))


if __name__ == "__main__":
    main()
