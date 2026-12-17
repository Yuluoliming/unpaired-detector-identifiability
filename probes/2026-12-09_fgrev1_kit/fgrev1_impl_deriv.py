# -*- coding: utf-8 -*-
"""Derivative parts of the from-SPEC implementation (outputs C, D2, D, self-checks S6, S8, S9).  Uses fgrev1_impl_fable.Block (also from SPEC).
usage: python -B fgrev1_impl_deriv.py --kit DIR --out DIR [--maxit N]"""
import ctypes, json, os, sys, time
import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fgrev1_impl_fable as B0
from fgrev1_impl_fable import sig, wrap, jb, NU, NB, MM, KB, IN, OUT

CHUNK = 2_000_000


def peak_mb():
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("pf", ctypes.c_ulong), ("peak", ctypes.c_size_t), ("ws", ctypes.c_size_t), ("a", ctypes.c_size_t), ("b", ctypes.c_size_t), ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", ctypes.c_size_t), ("pp", ctypes.c_size_t)]
    p = PMC(); p.cb = ctypes.sizeof(PMC)
    k32 = ctypes.WinDLL("kernel32"); k32.GetCurrentProcess.restype = ctypes.c_void_p
    ps = ctypes.WinDLL("psapi"); ps.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    ps.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(p), p.cb)
    return p.peak / 2 ** 20


def mass_d(b, x, sl):
    """mass and derivative of the mass w.r.t. the 8 field values of the two muons for pairs in slice sl; fields from x."""
    a = b.a
    g = lambda k: a[k][sl]
    out = {}
    cols, der, pt, rp_ = [], [], {}, {}
    for s, q in (("p", 1.0), ("n", -1.0)):
        grp, cell = g("grp" + s), g("cell" + s)
        corr = grp < 4
        r, c, gpt, ptd = g("r" + s), g("c" + s), g("gpt" + s), g("ptd" + s)
        E, O, K, L = x[cell], x[4608 + cell], x[9216 + cell // 96], x[9264 + cell // 96]
        rp = np.where(corr, c + (1 + K) * (r - c) + E + q * (ptd / 45.0) * O - L / ptd, r)
        rho = np.where(corr, (r - c) * (1 + K), r - c)
        out[s] = dict(corr=corr, r=r, c=c, gpt=gpt, ptd=ptd, cell=cell, rp=rp, pt=gpt / (1 + rp), dphi=q * KB * g("lever_cm" + s) / gpt * rho, lev=KB * g("lever_cm" + s) / gpt, q=q)
    P, N = out["p"], out["n"]
    dl = N["dphi"] - P["dphi"]
    dgen = wrap(g("pgn") - g("pgp"))
    sgn = np.where(dgen >= 0, 1.0, -1.0)
    a0 = dgen + g("f_pair") * (sgn * np.arccos(np.clip(g("cdphi"), -1, 1)) - dgen)
    chp, chn = np.cosh(g("erp")), np.cosh(g("ern"))
    shp, shn = np.sinh(g("erp")), np.sinh(g("ern"))
    Ep, En = np.sqrt((P["pt"] * chp) ** 2 + MM ** 2), np.sqrt((N["pt"] * chn) ** 2 + MM ** 2)
    cosD = np.cos(a0 + dl)
    m2 = 2 * MM ** 2 + 2 * (Ep * En - P["pt"] * N["pt"] * (cosD + shp * shn))
    m = np.sqrt(np.maximum(m2, 0.0))
    inv = np.where(m2 > 0, 0.5 / np.where(m > 0, m, 1.0), 0.0)
    dm_dptp = inv * 2 * (En * P["pt"] * chp ** 2 / Ep - N["pt"] * (cosD + shp * shn))
    dm_dptn = inv * 2 * (Ep * N["pt"] * chn ** 2 / En - P["pt"] * (cosD + shp * shn))
    dm_ddl = inv * 2 * P["pt"] * N["pt"] * np.sin(a0 + dl)
    cols, ders = [], []
    for s, dm_dpt in (("p", dm_dptp), ("n", dm_dptn)):
        M = out[s]
        q = M["q"]
        dpt_drp = -M["pt"] / (1 + M["rp"])
        z = np.where(M["corr"], 1.0, 0.0)
        cell = M["cell"]
        dK_dl = -M["lev"] * (M["r"] - M["c"]) * z
        cols += [cell, 4608 + cell, 9216 + cell // 96, 9264 + cell // 96]
        ders += [dm_dpt * dpt_drp * z, dm_dpt * dpt_drp * q * (M["ptd"] / 45.0) * z, dm_dpt * dpt_drp * (M["r"] - M["c"]) * z + dm_ddl * dK_dl, dm_dpt * dpt_drp * (-1.0 / M["ptd"]) * z]
    return m, cols, ders


def d_soft(m, lo, hi, tau):
    s1, s2 = sig((m - lo) / tau), sig((hi - m) / tau)
    return s1 * s2, (s1 * (1 - s1) * s2 - s1 * s2 * (1 - s2)) / tau


def jacobian(b, x, st):
    """J_r (nrow x NU, times dilution), J_mu (G x NU), J_v (G x NU) with memberships, band counts, dilution, normalisations held fixed."""
    nr, G = b.bins.size, b.G
    Jr = sp.csr_matrix((nr, NU)); Jm = sp.csr_matrix((G, NU)); Jv = sp.csr_matrix((G, NU))
    S0 = st["S0"]
    mu, v = st["mu"], st["v"]
    m2g = v + mu ** 2
    mean_b = st["mean"] / b.dil
    bc = b.bc
    s0b = b.phi_sums(("x", x))["s0"]
    for i0 in range(0, b.n, CHUNK):
        sl = slice(i0, min(i0 + CHUNK, b.n))
        sel = b.inb[sl]
        if not sel.any():
            continue
        m, cols, ders = mass_d(b, x, sl)
        idx = np.nonzero(sel)[0]
        m = m[idx]
        w = b.a["w"][sl][idx]
        xi = m - bc["m0"]
        pb, pg = b.pair_bin[sl][idx], b.pair_g[sl][idx]
        s, ds = d_soft(m, bc["lo"], bc["hi"], bc["tau"])
        ws, dws = w * s, w * ds
        cr = ((dws * (xi - mean_b[pb]) + ws) / s0b[pb]) * b.dil[pb]
        sg, dsg = d_soft(m, b.glo[pg], b.ghi[pg], b.gtau[pg])
        wg, dwg = w * sg, w * dsg
        dS0, dS1, dS2 = dwg, dwg * xi + wg, dwg * xi ** 2 + 2 * wg * xi
        S0g = S0[pg]
        cmu = (dS1 - mu[pg] * dS0) / S0g
        cv = dS2 / S0g - m2g[pg] * dS0 / S0g - 2 * mu[pg] * cmu
        rr = np.concatenate([pb] * 8); gg = np.concatenate([pg] * 8)
        cc = np.concatenate([c_[idx] for c_ in cols]); dd = np.concatenate([d_[idx] for d_ in ders])
        Jr = Jr + sp.coo_matrix((np.concatenate([cr] * 8) * dd, (rr, cc)), shape=(nr, NU)).tocsr()
        Jm = Jm + sp.coo_matrix((np.concatenate([cmu] * 8) * dd, (gg, cc)), shape=(G, NU)).tocsr()
        Jv = Jv + sp.coo_matrix((np.concatenate([cv] * 8) * dd, (gg, cc)), shape=(G, NU)).tocsr()
    return Jr.toarray(), Jm.toarray(), Jv.toarray()


def whiten(b, M):
    sw = np.bincount(b.g_of_row, b.w_r, b.G)
    if M.ndim == 1:
        mean = np.bincount(b.g_of_row, b.w_r * M, b.G) / sw
        return (M - mean[b.g_of_row]) * np.sqrt(b.w_r)
    acc = np.zeros((b.G, M.shape[1]))
    np.add.at(acc, b.g_of_row, M * b.w_r[:, None])
    return (M - (acc / sw[:, None])[b.g_of_row]) * np.sqrt(b.w_r)[:, None]


def gn(blocks, x, P, keep=None):
    """H, g of SPEC 3.2 and the three Jacobians' column-norm summary."""
    H = P.toarray().copy()
    g = -(P @ x)
    for b in blocks:
        st = b.stats(("x", x))
        Jr, Jm, Jv = jacobian(b, x, st)
        if keep is not None:
            keep.append((Jr, Jm, Jv, st))
        Jw = whiten(b, Jr)
        rw = whiten(b, b.y_r - st["mean"])
        H += Jw.T @ Jw
        g += Jw.T @ rw
        for J, y, f, w in ((Jm, b.y_mu, st["mu"], b.w_mu), (Jv, b.y_v, st["v"], b.w_v)):
            Js = J * np.sqrt(w)[:, None]
            H += Js.T @ Js
            g += Js.T @ ((y - f) * np.sqrt(w))
    return g, H


def objective(blocks, x, P):
    return sum(sum(b.chi2(("x", x))[0]) for b in blocks) + float(x @ (P @ x))


def main():
    t0 = time.time()
    maxit = int(B0.ARG("--maxit", "30"))
    xs, xa = np.load(os.path.join(IN, "x_stored.npy")), np.load(os.path.join(IN, "x_pass1.npy"))
    scale, A = np.load(os.path.join(IN, "scale.npy")), np.load(os.path.join(IN, "functionals_A.npy"))
    dirs = np.load(os.path.join(IN, "fd_directions.npy"))
    P = B0.prior_matrix()
    blocks = [B0.Block("Z"), B0.Block("J")]
    for b in blocks:
        b.setup(b.rows(("x", xa)))
    log, T = {}, {}
    ref = np.load(os.path.join(B0.ARG("--ref", "D:/otus_program_data/fgrev1_ref/smoke/reference"), "ref_gradient.npz"))
    tm = lambda k, t: T.__setitem__(k, {"s": round(time.time() - t, 2), "peak_MB_so_far": round(peak_mb())})
    # ---- C at x_stored
    t = time.time()
    objective(blocks, xs, P)
    tm("forward_objective_at_x_stored", t)
    t = time.time()
    keep = []
    g, H = gn(blocks, xs, P, keep)
    tm("jacobian_plus_H_build_at_x_stored", t)
    cf = sl.cho_factor(H)
    Hinv_At = sl.cho_solve(cf, A.T)
    sd48 = np.sqrt(np.einsum("ij,ji->i", A, Hinv_At))
    dgn = -2.0 * (dirs @ g)
    np.savez(os.path.join(OUT, "out_gradient.npz"), g_gn=g, directional_gn=dgn, directional_fd=np.load(os.path.join(OUT, "out_gradient_fd.npz"))["directional_fd"], sd48=sd48, est48=A @ xs)
    newton = A @ sl.cho_solve(cf, g - ref["g_gn"]) / sd48
    dxs = sl.cho_solve(cf, g)
    log["newton_step_at_x_stored"] = {"max_over_scale": float(np.abs(dxs / scale).max()), "by_block_over_scale": {k: float(np.abs(dxs[lo:hi] / scale[lo:hi]).max()) for k, lo, hi in (("E", 0, 4608), ("O", 4608, 9216), ("K", 9216, 9264), ("L", 9264, 9312))},
                                      "in_posterior_errors_of_48_max": float(np.abs(A @ dxs / sd48).max()), "g_over_scale_max": float(np.abs(g / scale).max())}
    np.save(os.path.join(OUT, "newton_step_at_x_stored.npy"), dxs)
    log["C"] = {"max_abs_g_diff": float(np.abs(g - ref["g_gn"]).max()), "max_rel_g_diff_to_max_abs_g": float(np.abs(g - ref["g_gn"]).max() / np.abs(ref["g_gn"]).max()),
                "newton_step_of_g_difference_in_posterior_errors_max": float(np.abs(newton).max()), "sd48_rel_diff_max": float(np.abs(sd48 / ref["sd48"] - 1).max()),
                "est48_abs_diff_max": float(np.abs(A @ xs - ref["est48"]).max())}
    # ---- D2
    t = time.time()
    g1, H1 = gn(blocks, xa, P)
    tm("jacobian_plus_H_build_at_x_pass1", t)
    c1 = sl.cho_factor(H1)
    step = sl.cho_solve(c1, g1)
    sd1 = np.sqrt(np.einsum("ij,ji->i", A, sl.cho_solve(c1, A.T)))
    np.savez(os.path.join(OUT, "out_step.npz"), step=step, step48=A @ step, sd48_at_pass1=sd1, step48_in_sd=(A @ step) / sd1, x_after=xa + step)
    # ---- S6: column check at x_stored
    sc = {}
    st0 = [k[3] for k in keep]
    Js = [k[:3] for k in keep]
    for kind, lo, hi in (("E", 0, 4608), ("O", 4608, 9216), ("K", 9216, 9264), ("L", 9264, 9312)):
        nrm = sum((J[:, lo:hi] ** 2).sum(0) for jj in Js for J in jj)
        col = lo + int(np.argmax(nrm))
        worst = 0.0
        for b, jj, st in zip(blocks, Js, st0):
            h = 1e-7
            xp, xm = xs.copy(), xs.copy()
            xp[col] += h; xm[col] -= h
            sp_, sm_ = b.stats(("x", xp)), b.stats(("x", xm))
            for J, key in ((jj[0], "mean"), (jj[1], "mu"), (jj[2], "v")):
                fd = (sp_[key] - sm_[key]) / (2 * h)
                worst = max(worst, float(np.abs(fd - J[:, col]).max() / max(np.abs(J[:, col]).max(), 1e-300)))
        sc["S6_%s_column_%d_max_rel_diff" % (kind, col)] = worst
    # ---- D: own root from x_pass1 (rows frozen), Newton with halving
    # SPEC 3.2 literally: Gauss-Newton, up to 5 halvings accepting F <= F(x) (else the last lam), stop when max|lam dx|/scale < tol; cap maxit
    tol = float(B0.ARG("--tol", "1e-3"))
    x = xs.copy() if "--from-stored" in sys.argv else xa.copy()
    f = objective(blocks, x, P)
    its = 0
    lams = []
    for its in range(1, maxit + 1):
        g, H = gn(blocks, x, P)
        dx = sl.cho_solve(sl.cho_factor(H), g)
        lam = 1.0
        for _ in range(5):
            f1 = objective(blocks, x + lam * dx, P)
            if f1 <= f:
                break
            lam /= 2
        x, f = x + lam * dx, f1
        lams.append(lam)
        sm = float(np.abs(lam * dx / scale).max())
        print("iter %d: lam %.4g step max/scale %.3e F %.9f (%.0f s)" % (its, lam, sm, f, time.time() - t0), flush=True)
        if sm < tol:
            break
    g, H = gn(blocks, x, P)
    cH = sl.cho_factor(H)
    sdx = np.sqrt(np.einsum("ij,ji->i", A, sl.cho_solve(cH, A.T)))
    gmax = float(np.abs(g / scale).max())
    Fs, Fa = objective(blocks, xs, P), objective(blocks, xa, P)
    own_minus_stored = float(np.abs(A @ (x - xs) / sd48).max())
    pts = [b.chi2(("x", x))[0] for b in blocks]
    np.savez(os.path.join(OUT, "out_solution.npz"), x=x, est48=A @ x, sd48=sdx)
    json.dump({"chi2_parts": pts, "prior_term": float(x @ (P @ x)), "F": f, "largest_g_over_scale": gmax, "iterations": its, "stopping_rule": "SPEC 3.2 Gauss-Newton with halving, stop max|lam dx|/scale < %g, cap %d" % (tol, maxit),
               "F_at_x_stored": Fs, "F_at_x_own": f, "own_minus_stored_max_in_posterior_errors": own_minus_stored, "sd48_rel_diff_to_ref_max": float(np.abs(sdx / ref["sd48"] - 1).max())},
              open(os.path.join(OUT, "out_solution.json"), "w"), indent=1)
    stepn = float(np.abs(sl.cho_solve(cH, g) / scale).max())
    sc.update({"S8_H_cholesky_ok_and_symmetry_error": float(np.abs(H - H.T).max()), "S8_largest_g_over_scale_at_root": gmax, "S8_newton_step_over_scale_at_root": stepn, "S9_F_own": f, "S9_F_stored": Fs, "S9_F_own_le_F_stored_plus_1e-9": bool(f <= Fs + 1e-9), "S9_F_at_x_pass1": Fa})
    log.update({"D_own_minus_stored_in_posterior_errors": own_minus_stored, "lams": lams, "iterations": its, "largest_g_over_scale": gmax})
    T["whole_run_s"] = round(time.time() - t0, 1)
    T["peak_MB_total"] = round(peak_mb())
    json.dump(sc, open(os.path.join(OUT, "selfchecks_deriv.json"), "w"), indent=1)
    json.dump({"timing": T, "log": log}, open(os.path.join(OUT, "run_notes_deriv.json"), "w"), indent=1)
    print(json.dumps({"timing": T, "log": log, "selfchecks": sc}, indent=1))


if __name__ == "__main__":
    main()
