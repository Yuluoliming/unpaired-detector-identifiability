"""Driver for FGREV1 outputs (smoke and full)."""
import argparse
import ctypes
import json
import os
import pickle
import sys
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fgrev1_core as C
import fgrev1_eval as E

T0 = time.time()


def elapsed():
    return round(time.time() - T0, 2)


def peak_mb():
    try:
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = wintypes.HANDLE
        h = k.GetCurrentProcess()
        f = ctypes.windll.psapi.GetProcessMemoryInfo
        f.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        f.restype = wintypes.BOOL
        f(h, ctypes.byref(pmc), pmc.cb)
        return round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 1)
    except Exception:
        return None


def load_all(root):
    cfg = C.load_config(root)
    P, parts = C.load_priors(root)
    scale = np.load(os.path.join(root, "scale.npy"))
    A = np.load(os.path.join(root, "functionals_A.npy"))
    fd = np.load(os.path.join(root, "fd_directions.npy"))
    x1 = np.load(os.path.join(root, "x_pass1.npy"))
    xs = np.load(os.path.join(root, "x_stored.npy"))
    return dict(cfg=cfg, P=P, parts=parts, scale=scale, A=A, fd=fd, x1=x1, xs=xs)


def get_blocks(root, cfg, x1, cache):
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            sus = pickle.load(f)
        t = time.time()
        blocks = []
        for blk in ["Z", "J"]:
            d = C.load_block(root, blk)
            su = sus[blk]
            d["m0"] = cfg["blocks"][blk]["m0"]
            blocks.append((d, su))
        print("loaded setup cache in", round(time.time() - t, 1), "s")
        return blocks
    t = time.time()
    blocks = []
    sus = {}
    for blk in ["Z", "J"]:
        d = C.load_block(root, blk)
        su = E.build_setup(d, C.load_data(root, blk), cfg, blk, x1)
        d["m0"] = cfg["blocks"][blk]["m0"]
        blocks.append((d, su))
        sus[blk] = su
    with open(cache, "wb") as f:
        pickle.dump(sus, f)
    print("built setup in", round(time.time() - t, 1), "s")
    return blocks


def F_of(x, blocks, P):
    tot = E.prior_quadratic(P, x)
    for d, su in blocks:
        ev = E.block_eval(x, d, su)
        cp, cm, cv, _, _ = E.chi2_parts(ev, su)
        tot += cp + cm + cv
    return tot


def stage_forward(args, dat, blocks):
    out = args.out
    os.makedirs(out, exist_ok=True)
    xs = dat["xs"]
    P = dat["P"]
    parts_zero = []
    parts_stored = []
    rows = []
    arrs = {}
    for d, su in blocks:
        blk = su["block"]
        ev0 = E.block_eval(np.zeros(9312), d, su)
        cp0 = E.chi2_parts(ev0, su)
        parts_zero.append([float(cp0[0]), float(cp0[1]), float(cp0[2])])
        evs = E.block_eval(xs, d, su)
        cps = E.chi2_parts(evs, su)
        parts_stored.append([float(cps[0]), float(cps[1]), float(cps[2])])
        rows.append({"phi_rows": int(su["npos"]), "groups": int(su["G"]),
                     "group_rows_used": int(su["ok"].sum())})
        p = blk + "_"
        arrs[p + "bins"] = su["bins"].astype(np.int64)
        arrs[p + "group_of_row"] = su["group_of_row"].astype(np.int64)
        arrs[p + "gkey"] = su["gkey"].astype(np.int64)
        arrs[p + "dil_r"] = su["dil_r"]
        arrs[p + "fg"] = su["fg"]
        arrs[p + "var_m_ref"] = su["var_m_ref"]
        arrs[p + "y_r"] = su["y_r"]
        arrs[p + "w_r"] = su["w_r"]
        arrs[p + "y_mu"] = su["y_mu"]
        arrs[p + "w_mu"] = su["w_mu"]
        arrs[p + "y_v"] = su["y_v"]
        arrs[p + "w_v"] = su["w_v"]
        arrs[p + "ok"] = su["ok"]
        arrs[p + "S0_data"] = su["S0_data"]
        arrs[p + "glo"] = su["glo"]
        arrs[p + "ghi"] = su["ghi"]
        arrs[p + "gtau"] = su["gtau"]
        arrs[p + "cH"] = su["cH"]
        arrs[p + "cL"] = su["cL"]
        arrs[p + "d_os"] = su["d_os"]
        if su["d_ss"] is not None:
            arrs[p + "d_ss"] = su["d_ss"]
        if su["d_band"] is not None:
            arrs[p + "d_band"] = su["d_band"]
        arrs[p + "neff_layer"] = su["neff_layer"]
        arrs[p + "mean_zero"] = ev0["mean_r"] * su["dil_r"]
        arrs[p + "mu_zero"] = ev0["mu"]
        arrs[p + "v_zero"] = ev0["v"]
        arrs[p + "mean_stored"] = evs["mean_r"] * su["dil_r"]
        arrs[p + "mu_stored"] = evs["mu"]
        arrs[p + "v_stored"] = evs["v"]
        arrs[p + "S0_stored"] = evs["S0"]
        arrs[p + "neff_stored"] = evs["neff"]
        arrs[p + "Gs_stored"] = evs["Gs"]
        arrs[p + "Bn_stored"] = evs["Bn"]
        arrs[p + "bin_pass1"] = su["bin1"].astype(np.int16)
        arrs[p + "bin_pass2"] = su["bin2"].astype(np.int16)
        print("forward block", blk, elapsed(), peak_mb(), flush=True)
    outj = {
        "chi2_parts_zero": parts_zero,
        "prior_zero": 0.0,
        "chi2_parts_stored": parts_stored,
        "prior_stored": E.prior_quadratic(P, xs),
        "rows": rows,
    }
    with open(os.path.join(out, "out_forward.json"), "w") as f:
        json.dump(outj, f, indent=1)
    np.savez(os.path.join(out, "out_arrays.npz"), **arrs)
    print("forward+arrays done", elapsed(), peak_mb())


def stage_gradient(args, dat, blocks):
    out = args.out
    P, A, fd = dat["P"], dat["A"], dat["fd"]
    xs = dat["xs"]
    H, g, F, chi = E.build_Hg(xs, blocks, P)
    fac = cho_factor(H, lower=True, overwrite_a=False)
    sd = E.sd48(fac, A)
    est = A @ xs
    dgn = -2.0 * (fd @ g)
    np.savez(os.path.join(out, "grad_partial.npz"), g_gn=g, directional_gn=dgn,
             sd48=sd, est48=est)
    with open(os.path.join(out, "grad_notes.json"), "w") as f:
        json.dump({"F_stored": float(F), "chi2_parts_stored": chi}, f, indent=1)
    print("gradient build done", elapsed(), peak_mb())


def stage_fd(args, dat, blocks):
    out = args.out
    xs = dat["xs"]
    fd = dat["fd"]
    P = dat["P"]
    h = 1e-5
    dfd = np.zeros(5)
    for k in range(5):
        dfd[k] = (F_of(xs + h * fd[k], blocks, P) - F_of(xs - h * fd[k], blocks, P)) / (2 * h)
        print("fd direction", k, dfd[k], elapsed(), flush=True)
    part = np.load(os.path.join(out, "grad_partial.npz"))
    np.savez(os.path.join(out, "out_gradient.npz"), g_gn=part["g_gn"],
             directional_gn=part["directional_gn"], directional_fd=dfd,
             sd48=part["sd48"], est48=part["est48"])
    with open(os.path.join(out, "grad_notes.json")) as f:
        note = json.load(f)
    note["directional_gn"] = [float(x) for x in part["directional_gn"]]
    note["directional_fd"] = [float(x) for x in dfd]
    note["directional_rel_diff"] = [float(abs(part["directional_gn"][k] - dfd[k])
                                          / max(abs(dfd[k]), 1e-300)) for k in range(5)]
    with open(os.path.join(out, "grad_notes.json"), "w") as f:
        json.dump(note, f, indent=1)
    print("fd done", elapsed(), peak_mb())


def stage_step(args, dat, blocks):
    out = args.out
    P, A, x1 = dat["P"], dat["A"], dat["x1"]
    H, g, F, chi = E.build_Hg(x1, blocks, P)
    fac = cho_factor(H, lower=True, overwrite_a=True)
    step = cho_solve(fac, g)
    step48 = A @ step
    sd = E.sd48(fac, A)
    np.savez(os.path.join(out, "out_step.npz"), step=step, step48=step48,
             sd48_at_pass1=sd, step48_in_sd=step48 / sd, x_after=x1 + step)
    with open(os.path.join(out, "out_step_notes.json"), "w") as f:
        json.dump({"F_pass1": float(F), "chi2_parts_pass1": chi,
                   "step_max_over_scale": float(np.max(np.abs(step) / dat["scale"]))}, f, indent=1)
    print("step done", elapsed(), peak_mb())


def stage_solve(args, dat, blocks):
    out = args.out
    P, A, scale, xs = dat["P"], dat["A"], dat["scale"], dat["xs"]
    state_path = os.path.join(out, "d_state.npz")
    if os.path.exists(state_path) and not args.restart:
        st = np.load(state_path)
        x = st["x"].copy()
        it = int(st["it"])
        done = bool(st["done"])
        Fhist = list(st["Fhist"])
    else:
        x = np.zeros(9312)
        it = 0
        done = False
        Fhist = []
    t_start = time.time()
    budget = args.budget
    tol = 1e-3
    while (not done) and it < 60:
        if time.time() - t_start > budget:
            break
        H, g, F, chi = E.build_Hg(x, blocks, P)
        fac = cho_factor(H, lower=True, overwrite_a=True)
        dx = cho_solve(fac, g)
        lam = 1.0
        Fn = None
        xnew = x
        for _ in range(5):
            xnew = x + lam * dx
            Fn = F_of(xnew, blocks, P)
            if Fn <= F:
                break
            lam /= 2.0
        step = float(np.max(np.abs(lam * dx) / scale))
        x = xnew
        it += 1
        Fhist.append(float(F))
        done = step < tol
        np.savez(state_path, x=x, it=it, done=done, Fhist=np.array(Fhist),
                 last_step=step, last_F=float(Fn))
        print("iter", it, "F", F, "Fn", Fn, "lam", lam, "step", step,
              "elapsed", round(time.time() - t_start, 1), flush=True)
        if it >= 60:
            break
    if not done:
        print("solve not finished; state saved after", it, "iterations")
        return
    # final build at the solution
    H, g, F, chi = E.build_Hg(x, blocks, P)
    fac = cho_factor(H, lower=True, overwrite_a=True)
    sd = E.sd48(fac, A)
    est = A @ x
    step_newton = cho_solve(fac, g)
    np.savez(os.path.join(out, "out_solution.npz"), x=x, est48=est, sd48=sd)
    Fstored = F_of(xs, blocks, P)
    Fpass1 = F_of(dat["x1"], blocks, P)
    outj = {
        "chi2_parts": chi,
        "prior": E.prior_quadratic(P, x),
        "F": float(F),
        "max_abs_g_over_scale": float(np.max(np.abs(g) / scale)),
        "newton_step_over_scale": float(np.max(np.abs(step_newton) / scale)),
        "iterations": it,
        "stopping_rule": "max |lam*dx|/scale < 1e-3, Gauss-Newton from x=0, pass-2 rows",
        "F_at_x_stored": float(Fstored),
        "F_at_x": float(F),
        "F_at_x_pass1": float(Fpass1),
    }
    with open(os.path.join(out, "out_solution.json"), "w") as f:
        json.dump(outj, f, indent=1)
    print("solve done", elapsed(), peak_mb())


def stage_checks(args, dat, blocks):
    out = args.out
    cfg, P, A, scale = dat["cfg"], dat["P"], dat["A"], dat["scale"]
    x1, xs = dat["x1"], dat["xs"]
    res = {}

    # S1
    mx_row = 0.0
    mx_mass = 0.0
    mx_stat = 0.0
    zeros = np.zeros(9312)
    for d, su in blocks:
        r_none = C.pass_rows(d, None)
        r_zero = C.pass_rows(d, zeros)
        mx_row = max(mx_row, float(np.max(np.abs(r_none.astype(np.int64) - r_zero.astype(np.int64)))))
        m_none = C.pair_kinematics(None, d)
        m_zero = C.pair_kinematics(zeros, d)
        mx_mass = max(mx_mass, float(np.max(np.abs(m_none - m_zero))))
        e_none = E.block_eval(None, d, su)
        e_zero = E.block_eval(zeros, d, su)
        for k in ["s0r", "s1r", "s2r", "Gs", "Bn", "S0", "mu", "v"]:
            a = e_none[k]; b = e_zero[k]
            den = max(np.max(np.abs(a)), 1e-300)
            mx_stat = max(mx_stat, float(np.max(np.abs(a - b)) / den))
    res["S1"] = {"rows_max_abs_diff": mx_row, "mass_max_abs_diff": mx_mass,
                 "stats_max_rel_diff": mx_stat,
                 "passed": bool(mx_row == 0 and mx_mass < 1e-12 and mx_stat < 1e-12)}

    # S2, S4, S10 at x = 0
    s2 = {}
    s4 = {}
    s10 = {}
    for d, su in blocks:
        blk = su["block"]
        ev = E.block_eval(zeros, d, su)
        w = d["w"]
        sel = su["sel"]
        gp = su["gpair_pair"][sel]
        m = C.pair_kinematics(zeros, d, sel)
        ws = w[sel] * C.soft_window(m, su["lo"], su["hi"], su["tau"])
        wg = w[sel] * C.soft_window(m, su["glo"][gp], su["ghi"][gp], su["gtau"][gp])
        s2[blk] = {"rows_rel": float(abs(ev["s0r"].sum() - ws.sum()) / max(ws.sum(), 1e-300)),
                   "groups_rel": float(abs(ev["Gs"][0].sum() - wg.sum()) / max(wg.sum(), 1e-300))}
        cnt = np.bincount(su["pos_pair"][sel], minlength=su["npos"])
        rows_per_group = np.bincount(su["group_of_row"], minlength=su["G"])
        s4[blk] = {"min_pairs_per_valid_row": int(cnt.min()),
                   "min_valid_rows_per_group": int(rows_per_group.min()),
                   "group_keys_increasing": bool(np.all(np.diff(su["gkey"]) > 0))}
        s10[blk] = {
            "sum_s0d": float(np.sum(dat_data_s0(root=args.root, blk=blk, bins=su["bins"]))),
            "sum_model_s0": float(np.sum(ev["s0r"])),
            "ratio": float(np.sum(dat_data_s0(root=args.root, blk=blk, bins=su["bins"]))
                           / max(ev["s0r"].sum(), 1e-300)),
        }
    res["S2"] = s2
    res["S4"] = s4
    res["S10"] = s10

    # S3 at x_stored
    s3 = {}
    for d, su in blocks:
        blk = su["block"]
        ev = E.block_eval(xs, d, su)
        _, _, _, e, mean_e = E.chi2_parts(ev, su)
        gr = su["group_of_row"]
        wr = su["w_r"]
        ew = np.sqrt(wr) * (e - mean_e[gr])
        wsum = np.bincount(gr, weights=wr * ew / np.sqrt(wr), minlength=su["G"])
        s3[blk] = float(np.max(np.abs(wsum)) /
                        max(np.max(np.abs(wr * e)), 1e-300))
    res["S3"] = s3

    # S5
    qs = float(xs @ (P @ xs))
    qr = C.prior_quadratic_rebuilt(xs, cfg)
    parts_sum = sum(dat["parts"].values())
    diff = (parts_sum - P)
    ok_chol = True
    try:
        cho_factor(P.toarray(), lower=True)
    except Exception:
        ok_chol = False
    res["S5"] = {"P_symmetric": bool((P - P.T).nnz == 0),
                 "P_cholesky_succeeds": bool(ok_chol),
                 "parts_sum_nnz_diff": int(diff.nnz),
                 "parts_sum_max_abs_diff": float(abs(diff).max()) if diff.nnz else 0.0,
                 "quad_sparse": qs, "quad_rebuilt": qr,
                 "quad_rel_diff": float(abs(qs - qr) / max(abs(qs), 1e-300)),
                 "passed": bool((P - P.T).nnz == 0 and ok_chol and diff.nnz == 0
                                and abs(qs - qr) / max(abs(qs), 1e-300) < 1e-9)}

    # S6
    s6 = {}
    for d, su in blocks:
        blk = su["block"]
        xs_ = xs
        evj = E.block_eval(xs_, d, su, need_jac=True)
        Jrow, Jmu, Jv = evj["Jrow"], evj["Jmu"], evj["Jv"]
        cH, cL = su["cH"], su["cL"]
        Bn0 = evj["Bn"]
        dil = su["dil_r"]
        recs = {}
        for tname, lo, hi in [("E", 0, 4608), ("O", 4608, 9216),
                              ("K", 9216, 9264), ("L", 9264, 9312)]:
            nrm = np.asarray(Jrow[:, lo:hi].power(2).sum(axis=0)).ravel().copy()
            if blk == "J" and Jmu.nnz:
                nrm += np.asarray(Jmu[:, lo:hi].power(2).sum(axis=0)).ravel()
                nrm += np.asarray(Jv[:, lo:hi].power(2).sum(axis=0)).ravel()
            c = lo + int(np.argmax(nrm))
            h = 1e-3 * scale[c]
            xp1 = xs_.copy(); xm1 = xs_.copy()
            xp2 = xs_.copy(); xm2 = xs_.copy()
            xp1[c] += h; xm1[c] -= h
            xp2[c] += 2 * h; xm2[c] -= 2 * h
            evp1 = E.block_eval(xp1, d, su)
            evm1 = E.block_eval(xm1, d, su)
            evp2 = E.block_eval(xp2, d, su)
            evm2 = E.block_eval(xm2, d, su)

            def d5(vp1, vm1, vp2, vm2):
                return (-vp2 + 8 * vp1 - 8 * vm1 + vm2) / (12 * h)

            fdrow = d5(evp1["mean_r"] * dil, evm1["mean_r"] * dil,
                       evp2["mean_r"] * dil, evm2["mean_r"] * dil)
            ana = Jrow[:, c].toarray().ravel()
            den = max(np.max(np.abs(ana)), 1e-300)
            erow = float(np.max(np.abs(fdrow - ana)) / den)

            def muv_bn0(evx):
                S0 = evx["Gs"][0] - cH[:, 0] * Bn0[1] - cL[:, 0] * Bn0[0]
                S1 = evx["Gs"][1] - cH[:, 1] * Bn0[1] - cL[:, 1] * Bn0[0]
                S2 = evx["Gs"][2] - cH[:, 2] * Bn0[1] - cL[:, 2] * Bn0[0]
                Sp = np.maximum(S0, 1e-30)
                mu = S1 / Sp
                v = S2 / Sp - mu ** 2
                return mu, v

            mup1, vp1_ = muv_bn0(evp1)
            mum1, vm1_ = muv_bn0(evm1)
            mup2, vp2_ = muv_bn0(evp2)
            mum2, vm2_ = muv_bn0(evm2)
            fdmu = d5(mup1, mum1, mup2, mum2)
            fdv = d5(vp1_, vm1_, vp2_, vm2_)
            am_mu = Jmu[:, c].toarray().ravel()
            am_v = Jv[:, c].toarray().ravel()
            emu = float(np.max(np.abs(fdmu - am_mu)) / max(np.max(np.abs(am_mu)), 1e-300))
            ev_ = float(np.max(np.abs(fdv - am_v)) / max(np.max(np.abs(am_v)), 1e-300))
            if blk == "J":
                fdmu2 = d5(evp1["mu"], evm1["mu"], evp2["mu"], evm2["mu"])
                fdv2 = d5(evp1["v"], evm1["v"], evp2["v"], evm2["v"])
                extra = float(max(np.max(np.abs(fdmu2 - fdmu)) / max(np.max(np.abs(fdmu)), 1e-300),
                                  np.max(np.abs(fdv2 - fdv)) / max(np.max(np.abs(fdv)), 1e-300)))
            else:
                extra = 0.0
            recs[tname] = {"column": int(c), "h": float(h),
                           "row_rel_err": erow, "mu_rel_err": emu, "v_rel_err": ev_,
                           "J_band_extra_rel": extra}
        s6[blk] = recs
    mx6 = 0.0
    for blk, recs in s6.items():
        for t, r in recs.items():
            mx6 = max(mx6, r["row_rel_err"], r["mu_rel_err"], r["v_rel_err"])
    res["S6"] = {"per_block": s6, "max_rel_err": mx6, "passed": bool(mx6 < 1e-6)}

    # S7
    mx7 = 0
    for d, su in blocks:
        r = C.pass_rows(d, None, use_lever=False)
        dphi0 = C.row_index(d["pg_p"], d["pg_n"], d["iep"], d["ien"])
        mx7 = max(mx7, int(np.max(np.abs(r.astype(np.int64) - dphi0.astype(np.int64)))))
    res["S7"] = {"max_row_diff": mx7, "passed": bool(mx7 == 0)}

    # S8/S9
    spath = os.path.join(out, "out_solution.npz")
    if os.path.exists(spath):
        xsol = np.load(spath)["x"]
        H, g, F, chi = E.build_Hg(xsol, blocks, P)
        fac = cho_factor(H, lower=True, overwrite_a=True)
        ns = cho_solve(fac, g)
        res["S8"] = {"H_cholesky_succeeds": True,
                     "newton_step_over_scale": float(np.max(np.abs(ns) / scale)),
                     "passed": True}
        res["S9"] = {"F_solution": float(F),
                     "F_x_stored": float(F_of(xs, blocks, P)),
                     "F_x_pass1": float(F_of(x1, blocks, P))}
    else:
        res["S8"] = {"note": "no out_solution.npz yet"}
        res["S9"] = {"note": "no out_solution.npz yet"}

    with open(os.path.join(out, "selfchecks.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("checks done", elapsed(), peak_mb())
    print(json.dumps({k: (v.get("passed") if isinstance(v, dict) else v)
                      for k, v in res.items() if k in ("S1", "S5", "S6", "S7")}))


def dat_data_s0(root, blk, bins):
    with np.load(os.path.join(root, blk + "_data.npz")) as z:
        return z["os"][bins, 0, 0]


def stage_notes(args, dat, blocks):
    out = args.out
    import platform
    notes = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
        "threads": {"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                    "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                    "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS")},
        "wall_time_s": elapsed(),
        "peak_memory_mb": peak_mb(),
    }
    with open(os.path.join(out, "run_notes.json"), "w") as f:
        json.dump(notes, f, indent=1)
    print("notes done", elapsed(), peak_mb())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", required=True,
                    choices=["setup", "forward", "gradient", "fd", "step", "solve", "checks", "notes"])
    ap.add_argument("--budget", type=float, default=180.0)
    ap.add_argument("--restart", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dat = load_all(args.root)
    cache = os.path.join(args.out, "setup_cache.pkl")
    if args.stage == "notes":
        blocks = None
    else:
        blocks = get_blocks(args.root, dat["cfg"], dat["x1"], cache)
    if args.stage == "setup":
        print("setup ready", elapsed(), peak_mb())
    elif args.stage == "forward":
        stage_forward(args, dat, blocks)
    elif args.stage == "gradient":
        stage_gradient(args, dat, blocks)
    elif args.stage == "fd":
        stage_fd(args, dat, blocks)
    elif args.stage == "step":
        stage_step(args, dat, blocks)
    elif args.stage == "solve":
        stage_solve(args, dat, blocks)
    elif args.stage == "checks":
        stage_checks(args, dat, blocks)
    elif args.stage == "notes":
        stage_notes(args, dat, blocks)


if __name__ == "__main__":
    main()
