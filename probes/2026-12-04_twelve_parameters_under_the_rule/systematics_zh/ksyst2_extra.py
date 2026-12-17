# -*- coding: utf-8 -*-
"""Systematic table, fit version 4: the two rows that need a different parameter layout.  Probe, sandbox.

Written BEFORE the run (2026-12-03).  Same protocol as ksyst2_rows.py (fixed point of freeze + two passes, tol 2e-4
sigma, entries in kbase2.json's sigma), but with the likelihood re-implemented here around kfit's pieces because the
parameter vector changes.  fitv2.py is imported, not edited.

  k2     background shape: a free quadratic term k2 per cell (k0 + k1 x + k2 x^2) for both resonances at once
         (77 parameters).  Residuals = kfit.residuals' rows with k2 in the control model, predict, window_cov, the
         window count and the dispersion-inflated frozen control denominators (rho_c of modelcov).  The charge-variance
         table and the model terms are the baseline's (measured at k2 = 0).  Entry = |theta - theta_ref| / sigma
         (one-sided, as the old row).  Size: the data's own k2 (a refit, not a one-sigma input) -> an upper bound, as
         the old row said.
  class  response-class split: {a, c, d} of both |eta| groups get their own J/psi value (70 parameters), prior rows
         once per fitted value (Z block keeps the twelve, the J/psi block only for the six freed).  Entry =
         max(|theta_Z - ref|, |theta_J - ref|) / sigma (the old row's rule).

Known answers:
  KB1  (k2) the residual vector of the 77-parameter layout at k2 = 0 equals fitv2.residuals at the reference to 1e-9,
       and the fit with k2 held at zero gives the reference's twelve to 1e-5 sigma.
  KB2  (class) the 64-parameter layout through the patched block map (no slot freed) gives the reference's twelve to
       1e-5 sigma; the 70-parameter residual vector at the tied point has chi2 = reference chi2 + sum(theta_free/prior)^2.
Predictions (probability):
  K1 (0.7) k2 lowers chi2 by 30 to 90 (old: 44 for the single fits, 3.45 below their sum jointly: 559.969 vs 615.971 linear).
  K2 (0.6) largest k2 entry between 0.5 and 2.0 sigma; sigma(kappa) grows by >20 per cent.
  K3 (0.6) class split: delta chi2 (tied start minus split fit) between 2 and 8, largest entry between 0.8 and 2.5.
usage: python -B ksyst2_extra.py -> ksyst2_extra.json
"""
import json
import os
import sys
import time

import numpy as np

import engine as E

F, KF, KB, KC, MC, K1, RES, L = E.F, E.KF, E.KB, E.KC, E.MC, E.K1, E.RES, E.L
J8 = sys.modules["bg_joint"]
NAMES, SIG = E.NAMES, E.SIG
NC = {r: len(KF.CELLS[r]) for r in RES}


# ------------------------------------------------------------------ k2 layout
def x5_of(x4):
    out = list(x4[:12])
    i = 12
    for r in RES:
        for k in range(NC[r]):
            out += list(x4[i:i + 4]) + [0.0]
            i += 4
    return np.array(out)


def x4_of(x5):
    out = list(x5[:12])
    i = 12
    for r in RES:
        for k in range(NC[r]):
            out += list(x5[i:i + 4])
            i += 5
    return np.array(out)


OFF5 = {"Z": 12, "J": 12 + 5 * NC["Z"]}


def bp5(x, r):
    return np.concatenate([x[:12], x[OFF5[r]:OFF5[r] + 5 * NC[r]]])


def per5(par, r):
    return {c: par[12 + 5 * k:17 + 5 * k] for k, c in enumerate(KF.CELLS[r])}


def whit5(x, ctx):
    out = {}
    for r in RES:
        b = ctx[r]
        par = bp5(x, r)
        per = per5(par, r)
        fw, mean, var, chg, M = KF.model_moments(par[:12], r, b["base"], b["der"], b["S"])
        lst = []
        for k, c in enumerate(KF.CELLS[r]):
            N_m, N_c, k0, k1, k2 = per[c]
            C = np.array(L.window_cov(b["recs"][k], fw[c] * N_m, mean[c], var[c], chg[c], k0, k1, m_res=KF.MRES[r],
                                      q2_m=KF.Q2, k2=k2), float)
            lst.append(J8._safe_chol(C))
        out[r] = lst
    return out


def sd5(x, ctx):
    out = {}
    for r in RES:
        per = per5(bp5(x, r), r)
        lst = []
        for k, c in enumerate(KF.CELLS[r]):
            rec = ctx[r]["recs"][k]
            N_m, N_c, k0, k1, k2 = per[c]
            kv = k0 + k1 * rec["xc"] + k2 * rec["xc"] ** 2
            mu = np.clip(rec["fc"] * N_c + kv * rec["sc"], 0, None)
            s2 = np.maximum(mu, 1.0) + np.maximum(kv, 0.0) ** 2 * rec["sc"]
            s2 = s2 + (MC.RHO[id(rec)] - 1.0) * np.maximum(kv, 0.0) ** 2 * rec["sc"]
            lst.append(np.sqrt(s2))
        out[r] = lst
    return out


def res5(x, ctx, C4, sd):
    out = []
    for r in RES:
        b = ctx[r]
        par = bp5(x, r)
        theta = par[:12]
        per = per5(par, r)
        fw, mean, var, chg, M = KF.model_moments(theta, r, b["base"], b["der"], b["S"])
        Lr = sum(float(per[c][0]) for c in KF.CELLS[r])
        for k, c in enumerate(KF.CELLS[r]):
            rec, dat = b["recs"][k], b["data"][c]
            N_m, N_c, k0, k1, k2 = per[c]
            N_mw = fw[c] * N_m
            kv = k0 + k1 * rec["xc"] + k2 * rec["xc"] ** 2
            sdc = sd[r][k] if sd is not None else np.sqrt(np.maximum(dat["dc"], 1.0) + np.maximum(kv, 0.0) ** 2 * rec["sc"])
            out.extend(list((dat["dc"] - (rec["fc"] * N_c + kv * rec["sc"])) / sdc))
            p = L.predict(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=KF.MRES[r], k2=k2)
            pred_w = (N_mw + k0 * float(rec["sw"].sum()) + k1 * float((rec["xw"] * rec["sw"]).sum())
                      + k2 * float((rec["xw"] ** 2 * rec["sw"]).sum()))
            d4 = np.array([dat["n_tot"] - pred_w, dat["mom"][0] - p["mean"], dat["mom"][1] - p["var"],
                           dat["mom"][2] - p["charge"]])
            out.extend(list(np.linalg.solve(C4[r][k], d4)))
            out.append((N_c - N_m) / max(L.TAIL_SIGMA * b["N_m0"][c], 1.0))
        if r == RES[0]:
            out.extend(list(theta / KF.PRIOR))
        for c in KF.CELLS[r]:
            out.append((per[c][0] / (Lr * M[c]) - 1.0) / KF.SIG_DELTA[r])
    return np.array(out)


def steps5(x):
    st = np.zeros(x.size)
    st[:12] = 1e-3 * KF.PRIOR
    for r in RES:
        i = OFF5[r]
        for k in range(NC[r]):
            for j, fl in enumerate((1.0, 1.0, 1e-3, 1e-4, 1e-3)):
                st[i + j] = 1e-4 * max(abs(x[i + j]), fl)
            i += 5
    return st


def jac5(x, ctx, C4, sd, free):
    st = steps5(x)
    r0 = res5(x, ctx, C4, sd)
    J = np.zeros((r0.size, x.size))
    for j in free:
        p, m = x.copy(), x.copy()
        p[j] += st[j]
        m[j] -= st[j]
        J[:, j] = (res5(p, ctx, C4, sd) - res5(m, ctx, C4, sd)) / (2 * st[j])
    return r0, J


def gn5(x, ctx, C4, sd, free, tol=1e-4, iters=40):
    x = x.copy()
    n_it = 0
    for n_it in range(1, iters + 1):
        r0, J = jac5(x, ctx, C4, sd, free)
        Jf = J[:, free]
        d, *_ = np.linalg.lstsq(Jf, -r0, rcond=None)
        cov = KF.scaled_cov(Jf.T @ Jf)
        x[free] += d
        mv = float(np.max(np.abs(d) / np.sqrt(np.maximum(np.diag(cov), 1e-300))))
        if mv < tol:
            break
    return x, n_it, mv


def fit5(x4ref, ctx, with_k2, tol=2e-4, max_freeze=14):
    x5 = x5_of(x4ref)
    free = [j for j in range(x5.size) if with_k2 or (j < 12) or ((j - 12) % 5 != 4 or j < 12)]
    free = [j for j in range(x5.size) if j < 12 or with_k2 or ((j - 12) % 5) != 4]
    steps = []
    for i in range(max_freeze):
        F.freeze(ctx, x4_of(x5))
        C4 = whit5(x5, ctx)
        xa, ia, ma = gn5(x5, ctx, C4, None, free)
        sd = sd5(xa, ctx)
        xb, ib, mb = gn5(xa, ctx, C4, sd, free)
        steps.append(float(np.max(np.abs(xb[:12] - x5[:12]) / SIG)))
        x5 = xb
        if steps[-1] < tol:
            break
    r = res5(x5, ctx, C4, sd)
    r0, J = jac5(x5, ctx, C4, sd, free)
    cov = KF.scaled_cov(J[:, free].T @ J[:, free])
    sg = np.sqrt(np.diag(cov))[:12]
    return {"x5": x5, "theta": x5[:12].copy(), "sigma": sg, "chi2": float(r @ r), "nrow": int(r.size),
            "nfreeze": len(steps), "steps": steps, "converged": bool(steps[-1] < tol), "r": r,
            "gn_iters": [int(ia), int(ib)], "gn_last_move": [ma, mb]}


# ------------------------------------------------------------------ class layout
FREE = [0, 4, 6, 10]   # a_g0, d_g0, a_g1, d_g1; the split of c is inert here (c held at 0), so c is not freed


def run_class(x4ref, ctx, free_slots, tol=2e-4, max_freeze=14):
    nf = len(free_slots)
    SL = {"Z": list(range(12 + nf, 32 + nf)), "J": list(range(32 + nf, 64 + nf))}
    bp_orig, sl_orig = KB.block_par, KB.SL

    def block_par(x, res):
        if res == "Z":
            return np.concatenate([x[:12], x[SL["Z"]]])
        th = x[:12].copy()
        th[free_slots] = x[12:12 + nf]
        return np.concatenate([th, x[SL["J"]]])

    KB.block_par, KB.SL = block_par, SL
    try:
        def r_of(x, ctx_):
            r = KB.r_of(x, ctx_)
            return np.concatenate([r, x[12:12 + nf] / KF.PRIOR[free_slots]]) if nf else r

        def jac(x, ctx_):
            st = np.zeros(x.size)
            st[:12] = 1e-3 * KF.PRIOR
            if nf:
                st[12:12 + nf] = 1e-3 * KF.PRIOR[free_slots]
            for res in RES:
                st[SL[res]] = KF.steps_of(block_par(x, res), res)[12:]
            r0 = r_of(x, ctx_)
            J = np.zeros((r0.size, x.size))
            for j in range(x.size):
                p, m = x.copy(), x.copy()
                p[j] += st[j]
                m[j] -= st[j]
                J[:, j] = (r_of(p, ctx_) - r_of(m, ctx_)) / (2 * st[j])
            return r0, J

        gnlog = []

        def gn(x, ctx_, iters=40, tol_=1e-4):
            x = x.copy()
            mvv = None
            for it in range(iters):
                r0, J = jac(x, ctx_)
                d, *_ = np.linalg.lstsq(J, -r0, rcond=None)
                cov = KF.scaled_cov(J.T @ J)
                x = x + d
                mvv = float(np.max(np.abs(d) / np.sqrt(np.maximum(np.diag(cov), 1e-300))))
                if mvv < tol_:
                    break
            gnlog.append((it + 1, mvv))
            return x

        def freeze(x, ctx_):
            KB.block_par, KB.SL = bp_orig, sl_orig
            F.freeze(ctx_, np.concatenate([x[:12], x[SL["Z"]], x[SL["J"]]]))
            KB.block_par, KB.SL = block_par, SL
            thJ = block_par(x, "J")[:12]
            for k, c in enumerate(KF.CELLS["J"]):
                MC.MTAB[id(ctx_["J"]["recs"][k])] = MC.model_cov(c, thJ, ("sampling", "derivative", "weight"))
            KB.refreeze(x, ctx_)

        xz = np.concatenate([x4ref[:12], x4ref[:12][free_slots], x4ref[12:]])
        x = xz.copy()
        steps = []
        for i in range(max_freeze):
            freeze(x, ctx)
            ctx["sd"] = None
            if i == 0:
                r_first = r_of(x, ctx)
            x1 = gn(x, ctx)
            ctx["sd"] = KB.sd_of(x1, ctx)
            x2 = gn(x1, ctx)
            thz, thj = x2[:12], block_par(x2, "J")[:12]
            ox, oj = x[:12], block_par(x, "J")[:12]
            steps.append(float(max(np.max(np.abs(thz - ox) / SIG), np.max(np.abs(thj - oj) / SIG))))
            x = x2
            if steps[-1] < tol:
                break
        r, J = jac(x, ctx)
        cov = KF.scaled_cov(J.T @ J)
        return {"x": x, "thZ": x[:12].copy(), "thJ": block_par(x, "J")[:12].copy(), "chi2": float(r @ r),
                "nfreeze": len(steps), "steps": steps, "converged": bool(steps[-1] < tol),
                "r_start": r_first, "cov": cov, "gn_iters": [gnlog[-2][0], gnlog[-1][0]] if len(gnlog) >= 2 else [gnlog[-1][0]],
                "gn_last_move": [gnlog[-2][1], gnlog[-1][1]] if len(gnlog) >= 2 else [gnlog[-1][1]]}
    finally:
        KB.block_par, KB.SL = bp_orig, sl_orig
        ctx["sd"] = None


def main():
    t0 = time.time()
    ctx = E.F.new_context()
    ref = E.fit_conv(np.array(E.KBASE["par"], float), ctx, tol=1e-5)
    xr, th0 = ref["par"], ref["theta"]
    out = {"label": "probe, sandbox; fit version 4: k2 and class rows", "names": NAMES, "sigma": SIG.tolist(),
           "ref_theta": th0.tolist(), "ref_chi2": ref["chi2"]}
    # ---- k2
    F.freeze(ctx, xr)
    rr = F.residuals(xr, ctx)
    C4 = whit5(x5_of(xr), ctx)
    # sd frozen as KB would at this point
    ctx["sd"] = KB.sd_of(xr, ctx)
    r_old = KB.r_of(xr, ctx)
    sdn = sd5(x5_of(xr), ctx)
    r_new = res5(x5_of(xr), ctx, [[c for c in C4[r]] for r in RES] and C4, sdn)
    ctx["sd"] = None
    # C4 in res5 is rebuilt here (k2 = 0) from the same frozen tables; compare with KB.r_of using ctx's own whiteners
    out["KB1_residual_difference"] = float(np.max(np.abs(r_old - r_new)))
    print("KB1 residual vector, max |difference| %.2e  (rows %d)" % (out["KB1_residual_difference"], r_new.size), flush=True)
    o0 = fit5(xr, ctx, False)
    out["KB1_fit_k2_off_dtheta_sigma"] = float(np.max(np.abs(o0["theta"] - th0) / SIG))
    print("KB1 k2 off: max dtheta %.2e sigma, chi2 %.4f (ref %.4f)" % (out["KB1_fit_k2_off_dtheta_sigma"], o0["chi2"], ref["chi2"]), flush=True)
    o2 = fit5(xr, ctx, True)
    sh = (o2["theta"] - th0) / SIG
    k2s = {}
    for r in RES:
        per = per5(bp5(o2["x5"], r), r)
        k2s[r] = {str(c): float(per[c][4]) for c in KF.CELLS[r]}
    print("k2 chi2 %.3f (off %.3f) cycles %d conv %s" % (o2["chi2"], o0["chi2"], o2["nfreeze"], o2["converged"]), flush=True)
    print("   shifts " + " ".join("%s %+.2f" % (n, v) for n, v in zip(NAMES, sh)), flush=True)
    print("   sigma ratio " + " ".join("%.2f" % v for v in o2["sigma"] / SIG), flush=True)
    out["gn_iters_ref"] = ref["gn_iters"]
    out["gn_iters_k2_off"] = o0["gn_iters"]
    out["k2"] = {"gn_iters": o2["gn_iters"], "gn_last_move": o2["gn_last_move"], "chi2": o2["chi2"], "chi2_k2_off": o0["chi2"], "nfreeze": o2["nfreeze"], "converged": o2["converged"],
                 "shift_sigma": sh.tolist(), "entry_sigma": np.abs(sh).tolist(), "sigma_ratio": (o2["sigma"] / SIG).tolist(),
                 "k2_values": k2s}
    # ---- class
    c0 = run_class(xr, ctx, [])
    out["gn_iters_class_tied"] = c0["gn_iters"]
    out["KB2_tied_dtheta_sigma"] = float(np.max(np.abs(c0["thZ"] - th0) / SIG))
    print("KB2 tied: max dtheta %.2e sigma, chi2 %.4f" % (out["KB2_tied_dtheta_sigma"], c0["chi2"]), flush=True)
    F.freeze(ctx, xr)
    ctx["sd"] = None
    r_t = KB.r_of(xr, ctx)
    ctx["sd"] = None
    c1 = run_class(xr, ctx, FREE)
    r_start = c1["r_start"]
    kb2b = float(r_start @ r_start) - (float(r_t @ r_t) + float(np.sum((th0[FREE] / KF.PRIOR[FREE]) ** 2)))
    out["KB2_start_chi2_identity"] = kb2b
    move = np.maximum(np.abs(c1["thZ"] - th0), np.abs(c1["thJ"] - th0)) / SIG
    print("class chi2 %.3f (tied %.3f; at the tied point in the split likelihood %.3f) cycles %d conv %s; KB2 identity %.2e" % (
        c1["chi2"], ref["chi2"], float(r_start @ r_start), c1["nfreeze"], c1["converged"], kb2b), flush=True)
    print("   entry " + " ".join("%s %.2f" % (n, v) for n, v in zip(NAMES, move)), flush=True)
    cv = c1["cov"]
    sZ = np.sqrt(np.diag(cv)[:12])
    sJ = SIG.copy()
    for i, k in enumerate(FREE):
        sJ[k] = np.sqrt(cv[12 + i, 12 + i])
    shared_fl = np.where(np.abs(c1["thZ"] - th0) >= np.abs(c1["thJ"] - th0), np.sqrt(np.maximum(sZ ** 2 - SIG ** 2, 0)), np.sqrt(np.maximum(sJ ** 2 - SIG ** 2, 0))) / SIG
    out["class_noise_floor_sigma"] = shared_fl.tolist()
    out["class_move_over_floor"] = np.where(shared_fl > 0, move / np.where(shared_fl > 0, shared_fl, 1), 0).tolist()
    out["class"] = {"gn_iters": c1["gn_iters"], "gn_last_move": c1["gn_last_move"], "chi2": c1["chi2"], "chi2_split_likelihood_at_tied_point": float(r_start @ r_start),
                    "delta_chi2": float(r_start @ r_start) - c1["chi2"], "nfreeze": c1["nfreeze"], "converged": c1["converged"],
                    "thZ": c1["thZ"].tolist(), "thJ": c1["thJ"].tolist(), "entry_sigma": move.tolist(), "free": [NAMES[k] for k in FREE],
                    "note": "baseline kbase4_Vzh.json: c_g0, s_g0, c_g1, s_g1 held at zero by fitv4 (model does not respond to them); the split of c is inert and is not freed here, only the splits of a and d (4 parameters); s was never split. Entries of c and s are 0 by construction."}
    out["seconds"] = time.time() - t0
    json.dump(out, open(os.path.join(E.HERE, "ksyst2_extra.json"), "w", encoding="utf-8"), indent=1)
    print("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
