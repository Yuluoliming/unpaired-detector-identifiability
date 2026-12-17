"""Setup and evaluation for FGREV1: rows, groups, data sums, statistics, Jacobians."""
import numpy as np
from scipy import sparse
from scipy.linalg import cho_solve

import fgrev1_core as C

NU = 9312
NG = 4608


def chunks(n, size):
    for k in range(0, n, size):
        yield slice(k, min(k + size, n))


def side_band_coeffs(lo_g, hi_g, tau_g, cfg):
    """cH, cL arrays (G,3) for J from the group windows."""
    G = len(lo_g)
    cP = np.zeros((G, 3))
    cM = np.zeros((G, 3))
    D = 0.09
    u = 0.215
    for g in range(G):
        a = lo_g[g] - cfg["blocks"]["J"]["m0"]
        b = hi_g[g] - cfg["blocks"]["J"]["m0"]
        tau = tau_g[g]
        xs = np.linspace(a - 14 * tau, b + 14 * tau, 8001)
        s = C.sigmoid((xs - a) / tau) * C.sigmoid((b - xs) / tau)
        W = [np.trapz(s * xs ** k, xs) for k in range(4)]
        for k in range(3):
            cP[g, k] = W[k] / (2 * D)
            cM[g, k] = W[k + 1] / (2 * u * D)
    return cP + cM, cP - cM


def frozen_side_band_coeffs(block, cfg):
    b = cfg["blocks"][block]
    a = b["lo"] - b["m0"]
    bb = b["hi"] - b["m0"]
    tau = b["tau"]
    xs = np.linspace(a - 14 * tau, bb + 14 * tau, 8001)
    s = C.sigmoid((xs - a) / tau) * C.sigmoid((bb - xs) / tau)
    W = [np.trapz(s * xs ** k, xs) for k in range(4)]
    cP = np.array([W[k] / 0.18 for k in range(3)])
    cM = np.array([W[k + 1] / (2 * 0.215 * 0.09) for k in range(3)])
    return cP + cM, cP - cM


def layer_params(cfg, block):
    p = cfg["layer_parameters_by_group"][block]
    out = {}
    for key in ["a", "d", "kappa", "eps"]:
        v = np.zeros(5)
        v[:4] = p[key]
        out[key] = v
    return out


def build_setup(d, data, cfg, block, x_pass1, chunk=1_000_000):
    os_, ss, band, hw = data
    b = cfg["blocks"][block]
    m0, lo, hi, tau = b["m0"], b["lo"], b["hi"], b["tau"]
    n = len(d["r_p"])
    w = d["w"]

    bin1 = C.pass_rows(d, None)
    bin2 = C.pass_rows(d, x_pass1)

    mass0 = C.pair_kinematics(None, d)
    ws0 = w * C.soft_window(mass0, lo, hi, tau)
    s0 = np.bincount(bin2, weights=ws0, minlength=9216)
    s2 = np.bincount(bin2, weights=ws0 * ws0, minlength=9216)
    neff0 = np.where(s2 > 0, s0 * s0 / np.maximum(s2, 1e-300), 0.0)

    A = os_[:, 0, 0:6]
    s0d = A[:, 0]
    mean_d = np.where(s0d > 0, A[:, 1] / np.maximum(s0d, 1e-300), np.nan)
    var_d = (A[:, 5] - 2 * mean_d * A[:, 4] + mean_d ** 2 * A[:, 3]) \
        / np.maximum(s0d, 1e-300) ** 2
    valid = (s0d >= 100) & (neff0 >= 100) & np.isfinite(var_d) & (var_d > 0)
    bins = np.where(valid)[0].astype(np.int64)
    npos = len(bins)

    row2pos = -np.ones(9216, dtype=np.int32)
    row2pos[bins] = np.arange(npos, dtype=np.int32)
    pos_pair = row2pos[bin2]
    sel = np.where(pos_pair >= 0)[0].astype(np.int64)

    iep = bins // (12 * 8 * 12)
    rem = bins % (12 * 8 * 12)
    jp = rem // (8 * 12)
    rem2 = rem % (8 * 12)
    ien = rem2 // 12
    jn = rem2 % 12
    key = (iep * 8 + ien) * 12 + ((jn - jp) % 12)
    gkey = np.unique(key)
    G = len(gkey)
    group_of_row = np.searchsorted(gkey, key).astype(np.int32)
    gpair_pair = np.where(pos_pair >= 0, group_of_row[np.maximum(pos_pair, 0)], -1).astype(np.int32)

    h = hw[1][gkey]
    glo = m0 - h
    ghi = m0 + h
    gtau = 0.025 * h

    # data aggregates, WI = 2
    d_os = np.zeros((G, 8))
    for a in range(8):
        d_os[:, a] = np.bincount(group_of_row, weights=os_[bins, 2, a], minlength=G)
    d_ss = None
    if block == "Z":
        d_ss = np.zeros((G, 8))
        for a in range(8):
            d_ss[:, a] = np.bincount(group_of_row, weights=ss[bins, 2, a], minlength=G)
    d_band = None
    if block == "J":
        d_band = np.zeros((G, 2))
        d_band[:, 0] = np.bincount(group_of_row, weights=band[bins, 0], minlength=G)
        d_band[:, 1] = np.bincount(group_of_row, weights=band[bins, 1], minlength=G)

    # frozen-window data aggregates for the dilution
    f_os0 = np.bincount(group_of_row, weights=os_[bins, 0, 0], minlength=G)
    f_ss0 = None
    if block == "Z":
        f_ss0 = np.bincount(group_of_row, weights=ss[bins, 0, 0], minlength=G)

    kappa_ss = cfg["same_sign_factor_Z"]
    if block == "J":
        cH, cL = side_band_coeffs(glo, ghi, gtau, cfg)
        cHf, cLf = frozen_side_band_coeffs(block, cfg)
        N_L = d_band[:, 0]
        N_H = d_band[:, 1]
        S0f = f_os0 - (cHf[0] * N_H + cLf[0] * N_L)
    else:
        cH = np.zeros((G, 3))
        cL = np.zeros((G, 3))
        N_L = np.zeros(G)
        N_H = np.zeros(G)
        S0f = f_os0 - kappa_ss * f_ss0

    raw0 = f_os0
    with np.errstate(divide="ignore", invalid="ignore"):
        fg = 1.0 - S0f / raw0
    fg = np.nan_to_num(fg, nan=0.0)
    fg = np.clip(fg, 0.0, 0.9)
    dil_r = 1.0 - fg[group_of_row]

    # data group statistics and errors
    if block == "Z":
        S0d = d_os[:, 0] - kappa_ss * d_ss[:, 0]
        S1d = d_os[:, 1] - kappa_ss * d_ss[:, 1]
        S2d = d_os[:, 2] - kappa_ss * d_ss[:, 2]
        Cm = np.zeros((G, 3, 3))
        for j in range(3):
            for k in range(3):
                Cm[:, j, k] = d_os[:, 3 + j + k] + kappa_ss ** 2 * d_ss[:, 3 + j + k]
    else:
        S0d = d_os[:, 0] - (cH[:, 0] * N_H + cL[:, 0] * N_L)
        S1d = d_os[:, 1] - (cH[:, 1] * N_H + cL[:, 1] * N_L)
        S2d = d_os[:, 2] - (cH[:, 2] * N_H + cL[:, 2] * N_L)
        Cm = np.zeros((G, 3, 3))
        for j in range(3):
            for k in range(3):
                Cm[:, j, k] = d_os[:, 3 + j + k] \
                    + cH[:, j] * cH[:, k] * N_H + cL[:, j] * cL[:, k] * N_L
    with np.errstate(divide="ignore", invalid="ignore"):
        mu_d = S1d / S0d
        m2_d = S2d / S0d
        v_d = m2_d - mu_d ** 2
    S0safe = np.where(np.isfinite(S0d) & (S0d != 0), S0d, np.nan)
    gmu = np.stack([-mu_d / S0safe, 1.0 / S0safe, np.zeros(G)], axis=1)
    gv = np.stack([(2 * mu_d ** 2 - m2_d) / S0safe, -2 * mu_d / S0safe,
                   1.0 / S0safe], axis=1)
    var_mu = np.einsum("gj,gjk,gk->g", gmu, Cm, gmu)
    var_v = np.einsum("gj,gjk,gk->g", gv, Cm, gv)

    # layer: neff and var_m_ref
    lay = layer_params(cfg, block)
    r0 = np.zeros(npos); r1 = np.zeros(npos); r2 = np.zeros(npos)
    r3 = np.zeros(npos); r4 = np.zeros(npos); r5 = np.zeros(npos)
    gl0 = np.zeros(G); gl5 = np.zeros(G)
    for sl in chunks(len(sel), chunk):
        si = sel[sl]
        ml = C.pair_kinematics(None, d, si, layer=lay)
        xl = ml - m0
        wsl = w[si] * C.soft_window(ml, lo, hi, tau)
        gp = gpair_pair[si]
        wgl = w[si] * C.soft_window(ml, glo[gp], ghi[gp], gtau[gp])
        rp = pos_pair[si]
        r0 += np.bincount(rp, weights=wsl, minlength=npos)
        r1 += np.bincount(rp, weights=wsl * xl, minlength=npos)
        r2 += np.bincount(rp, weights=wsl * xl * xl, minlength=npos)
        r3 += np.bincount(rp, weights=wsl * wsl, minlength=npos)
        r4 += np.bincount(rp, weights=wsl * wsl * xl, minlength=npos)
        r5 += np.bincount(rp, weights=wsl * wsl * xl * xl, minlength=npos)
        gl0 += np.bincount(gp, weights=wgl, minlength=G)
        gl5 += np.bincount(gp, weights=wgl * wgl, minlength=G)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_l = r1 / r0
        var_m_ref = (r5 - 2 * mean_l * r4 + mean_l ** 2 * r3) / r0 ** 2
        neff_layer = np.where(gl5 > 0, gl0 ** 2 / np.maximum(gl5, 1e-300), 0.0)

    y_r = mean_d[bins]
    w_r = 1.0 / (var_d[bins] + var_m_ref)

    infl = 1.0 + S0d / np.maximum(neff_layer, 1e-300)
    ok = (S0d >= 400) & (neff_layer >= 400) \
        & np.isfinite(mu_d) & np.isfinite(v_d) \
        & np.isfinite(var_mu) & np.isfinite(var_v) \
        & (var_mu > 0) & (var_v > 0)
    ok = ok & (S0d > 0)
    y_mu = np.where(ok, mu_d, 0.0)
    y_v = np.where(ok, v_d, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        w_mu = np.where(ok, 1.0 / (var_mu * infl), 0.0)
        w_v = np.where(ok, 1.0 / (var_v * infl), 0.0)

    setup = dict(
        block=block, m0=m0, lo=lo, hi=hi, tau=tau, kappa_ss=kappa_ss,
        bin1=bin1, bin2=bin2, bins=bins, npos=npos, sel=sel,
        pos_pair=pos_pair, gpair_pair=gpair_pair,
        gkey=gkey, G=G, group_of_row=group_of_row,
        glo=glo, ghi=ghi, gtau=gtau,
        cH=cH, cL=cL, N_L=N_L, N_H=N_H,
        d_os=d_os, d_ss=d_ss, d_band=d_band, f_os0=f_os0,
        S0_data=S0d, mu_d=mu_d, v_d=v_d, var_mu=var_mu, var_v=var_v,
        fg=fg, dil_r=dil_r, y_r=y_r, w_r=w_r,
        ok=ok, y_mu=y_mu, w_mu=w_mu, y_v=y_v, w_v=w_v,
        neff_layer=neff_layer, var_m_ref=var_m_ref, infl=infl,
        layer=lay, n=n,
    )
    return setup


def _scatter_row(idx_units, weights, npos, UNIT, offset, acc):
    vals = np.bincount(idx_units, weights=weights, minlength=npos * UNIT)
    nz = np.nonzero(vals)[0]
    if len(nz) == 0:
        return
    rows = (nz // UNIT).astype(np.int64)
    cols = (nz % UNIT + offset).astype(np.int64)
    acc["rows"].append(rows)
    acc["cols"].append(cols)
    acc["vals"].append(vals[nz])


def _new_acc():
    return {"rows": [], "cols": [], "vals": []}


def _finish_acc(acc, nout):
    if not acc["rows"]:
        return sparse.csr_matrix((nout, NU))
    rows = np.concatenate(acc["rows"])
    cols = np.concatenate(acc["cols"])
    vals = np.concatenate(acc["vals"])
    return sparse.coo_matrix((vals, (rows, cols)), shape=(nout, NU)).tocsr()


def block_eval(x, d, setup, need_jac=False, chunk=1_000_000):
    """Pass-1 (and optionally pass-2) statistics of one block at field vector x."""
    m0, lo, hi, tau = setup["m0"], setup["lo"], setup["hi"], setup["tau"]
    npos, G = setup["npos"], setup["G"]
    sel = setup["sel"]
    pos_pair = setup["pos_pair"]
    gpair_pair = setup["gpair_pair"]
    w = d["w"]
    glo, ghi, gtau = setup["glo"], setup["ghi"], setup["gtau"]

    s0r = np.zeros(npos); s1r = np.zeros(npos); s2r = np.zeros(npos)
    Gs = np.zeros((6, G))
    Bn = np.zeros((2, G))
    isJ = setup["block"] == "J"

    for sl in chunks(len(sel), chunk):
        si = sel[sl]
        mass = C.pair_kinematics(x, d, si)
        xi = mass - m0
        wi = w[si]
        ws = wi * C.soft_window(mass, lo, hi, tau)
        gp = gpair_pair[si]
        wg = wi * C.soft_window(mass, glo[gp], ghi[gp], gtau[gp])
        rp = pos_pair[si]
        s0r += np.bincount(rp, weights=ws, minlength=npos)
        s1r += np.bincount(rp, weights=ws * xi, minlength=npos)
        s2r += np.bincount(rp, weights=ws * xi * xi, minlength=npos)
        wx = wg
        for k in range(5):
            Gs[k] += np.bincount(gp, weights=wx, minlength=G)
            wx = wx * xi
        Gs[5] += np.bincount(gp, weights=wg * wg, minlength=G)
        if isJ:
            b0 = (xi >= -0.26) & (xi < -0.17)
            b1 = (xi >= 0.17) & (xi < 0.26)
            Bn[0] += np.bincount(gp, weights=wi * b0, minlength=G)
            Bn[1] += np.bincount(gp, weights=wi * b1, minlength=G)

    with np.errstate(divide="ignore", invalid="ignore"):
        mean_r = s1r / s0r
    S0 = Gs[0] - setup["cH"][:, 0] * Bn[1] - setup["cL"][:, 0] * Bn[0]
    S1 = Gs[1] - setup["cH"][:, 1] * Bn[1] - setup["cL"][:, 1] * Bn[0]
    S2 = Gs[2] - setup["cH"][:, 2] * Bn[1] - setup["cL"][:, 2] * Bn[0]
    S0pos = np.maximum(S0, 1e-30)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = S1 / S0pos
        v = S2 / S0pos - mu ** 2
        neff = np.where(Gs[5] > 0, Gs[0] ** 2 / np.maximum(Gs[5], 1e-300), 0.0)

    out = dict(s0r=s0r, s1r=s1r, s2r=s2r, mean_r=mean_r, Gs=Gs, Bn=Bn,
               S0=S0, mu=mu, v=v, neff=neff)
    if not need_jac:
        return out

    acc_row = _new_acc()
    acc_mu = _new_acc()
    acc_v = _new_acc()
    cH, cL = setup["cH"], setup["cL"]

    for sl in chunks(len(sel), chunk):
        si = sel[sl]
        mass, gr = C.pair_kinematics(x, d, si, need_grad=True)
        (dm_Ep, dm_Op, dm_Kp, dm_Lp, dm_En, dm_On, dm_Kn, dm_Ln) = gr
        xi = mass - m0
        wi = w[si]
        sw = C.soft_window(mass, lo, hi, tau)
        dsw = C.soft_window_d(mass, lo, hi, tau)
        ws = wi * sw
        ws_d = wi * dsw
        rp = pos_pair[si]
        gp = gpair_pair[si]
        gsoft = C.soft_window(mass, glo[gp], ghi[gp], gtau[gp])
        gsoft_d = C.soft_window_d(mass, glo[gp], ghi[gp], gtau[gp])
        wg = wi * gsoft
        wg_d = wi * gsoft_d

        # row: J_r = dil * d(mean)/dx
        coef_r = setup["dil_r"][rp] * (ws + ws_d * (xi - mean_r[rp])) / s0r[rp]
        cp = d["cell_p"][si].astype(np.int64)
        cn = d["cell_n"][si].astype(np.int64)
        ep = cp // 96
        en = cn // 96
        rp64 = rp.astype(np.int64)
        idx_e = np.concatenate([rp64 * NG + cp, rp64 * NG + cn])
        _scatter_row(idx_e, np.concatenate([coef_r * dm_Ep, coef_r * dm_En]),
                     npos, NG, 0, acc_row)
        _scatter_row(idx_e, np.concatenate([coef_r * dm_Op, coef_r * dm_On]),
                     npos, NG, NG, acc_row)
        idx_k = np.concatenate([rp64 * 48 + ep, rp64 * 48 + en])
        _scatter_row(idx_k, np.concatenate([coef_r * dm_Kp, coef_r * dm_Kn]),
                     npos, 48, 9216, acc_row)
        _scatter_row(idx_k, np.concatenate([coef_r * dm_Lp, coef_r * dm_Ln]),
                     npos, 48, 9264, acc_row)

        # group: dmu, dv
        A0 = wg_d
        A1 = wg_d * xi + wg
        A2 = wg_d * xi * xi + 2.0 * wg * xi
        mu_i = mu[gp]; v_i = v[gp]; S0_i = np.maximum(S0[gp], 1e-30)
        cmu = (A1 - mu_i * A0) / S0_i
        cv = (A2 - 2.0 * mu_i * A1 + (mu_i ** 2 - v_i) * A0) / S0_i
        gp64 = gp.astype(np.int64)
        idx_ge = np.concatenate([gp64 * NG + cp, gp64 * NG + cn])
        _scatter_row(idx_ge, np.concatenate([cmu * dm_Ep, cmu * dm_En]), G, NG, 0, acc_mu)
        _scatter_row(idx_ge, np.concatenate([cmu * dm_Op, cmu * dm_On]), G, NG, NG, acc_mu)
        idx_gk = np.concatenate([gp64 * 48 + ep, gp64 * 48 + en])
        _scatter_row(idx_gk, np.concatenate([cmu * dm_Kp, cmu * dm_Kn]), G, 48, 9216, acc_mu)
        _scatter_row(idx_gk, np.concatenate([cmu * dm_Lp, cmu * dm_Ln]), G, 48, 9264, acc_mu)
        _scatter_row(idx_ge, np.concatenate([cv * dm_Ep, cv * dm_En]), G, NG, 0, acc_v)
        _scatter_row(idx_ge, np.concatenate([cv * dm_Op, cv * dm_On]), G, NG, NG, acc_v)
        _scatter_row(idx_gk, np.concatenate([cv * dm_Kp, cv * dm_Kn]), G, 48, 9216, acc_v)
        _scatter_row(idx_gk, np.concatenate([cv * dm_Lp, cv * dm_Ln]), G, 48, 9264, acc_v)

    out["Jrow"] = _finish_acc(acc_row, npos)
    out["Jmu"] = _finish_acc(acc_mu, G)
    out["Jv"] = _finish_acc(acc_v, G)
    return out


def chi2_parts(ev, setup):
    s0r, mean_r, mu, v = ev["s0r"], ev["mean_r"], ev["mu"], ev["v"]
    y_r, w_r, dil = setup["y_r"], setup["w_r"], setup["dil_r"]
    y_mu, w_mu, y_v, w_v = setup["y_mu"], setup["w_mu"], setup["y_v"], setup["w_v"]
    gr = setup["group_of_row"]
    e = y_r - mean_r * dil
    sw = np.bincount(gr, weights=w_r, minlength=setup["G"])
    swe = np.bincount(gr, weights=w_r * e, minlength=setup["G"])
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_e = swe / sw
    ew = np.sqrt(w_r) * (e - mean_e[gr])
    chi2_phi = float(ew @ ew)
    ok = setup["ok"]
    chi2_mean = float(np.sum(ok * w_mu * (y_mu - mu) ** 2))
    chi2_var = float(np.sum(ok * w_v * (y_v - v) ** 2))
    return chi2_phi, chi2_mean, chi2_var, e, mean_e


def prior_quadratic(P, x):
    return float(x @ (P @ x))


def rows_by_group(setup):
    npos, G = setup["npos"], setup["G"]
    gr = setup["group_of_row"]
    order = np.argsort(gr, kind="stable")
    gsorted = gr[order]
    bounds = np.searchsorted(gsorted, np.arange(G + 1))
    return [order[bounds[g]:bounds[g + 1]] for g in range(G)]


def _add_block_sym(H, cols, M):
    """H += M scattered on the (sorted, unique) global columns cols.

    cols is split into runs of consecutive integers so that the update is a
    set of contiguous block additions (much faster than fancy indexing).
    """
    n = len(cols)
    if n == 0:
        return
    brk = np.where(np.diff(cols) != 1)[0]
    starts = np.concatenate(([0], brk + 1, [n]))
    nr = len(starts) - 1
    c0 = [int(cols[starts[a]]) for a in range(nr)]
    c1 = [int(cols[starts[a + 1] - 1]) + 1 for a in range(nr)]
    for a in range(nr):
        i0, i1 = starts[a], starts[a + 1]
        for b in range(a, nr):
            j0, j1 = starts[b], starts[b + 1]
            blk = M[i0:i1, j0:j1]
            H[c0[a]:c1[a], c0[b]:c1[b]] += blk
            if a != b:
                H[c0[b]:c1[b], c0[a]:c1[a]] += blk.T


def build_Hg(x, blocks, P, setup_rows=None):
    """H (dense) and g of the Gauss-Newton system of 3.2 at x."""
    H = P.toarray()
    g = -(P @ x)
    parts = []
    Fsum = 0.0
    for d, su in blocks:
        ev = block_eval(x, d, su, need_jac=True)
        cp, cm, cv, e, mean_e = chi2_parts(ev, su)
        parts.append((cp, cm, cv))
        Fsum += cp + cm + cv
        if setup_rows is None:
            rbg = rows_by_group(su)
        else:
            rbg = setup_rows[su["block"]]
        Jrow = ev["Jrow"]
        wr = su["w_r"]
        G = su["G"]
        for gg in range(G):
            idx = rbg[gg]
            sub = Jrow[idx]
            cols = np.unique(sub.indices)
            A = sub[:, cols].toarray()
            ww = wr[idx]
            sw = ww.sum()
            Aw = np.sqrt(ww)[:, None] * (A - (ww @ A) / sw)
            H[np.ix_(cols, cols)] += Aw.T @ Aw
            rw = np.sqrt(ww) * (e[idx] - mean_e[gg])
            g[cols] += Aw.T @ rw
        Jmu, Jv = ev["Jmu"], ev["Jv"]
        ok = su["ok"]; wmu = su["w_mu"]; wv = su["w_v"]
        ymu = su["y_mu"]; yv = su["y_v"]
        mu = ev["mu"]; v = ev["v"]
        for gg in range(G):
            if not ok[gg]:
                continue
            bm = Jmu.getrow(gg)
            bv = Jv.getrow(gg)
            cols = np.union1d(bm.indices, bv.indices)
            am = np.zeros(NU); am[bm.indices] = bm.data
            av = np.zeros(NU); av[bv.indices] = bv.data
            M = wmu[gg] * np.outer(am[cols], am[cols]) \
                + wv[gg] * np.outer(av[cols], av[cols])
            H[np.ix_(cols, cols)] += M
            g[cols] += wmu[gg] * am[cols] * (ymu[gg] - mu[gg]) \
                + wv[gg] * av[cols] * (yv[gg] - v[gg])
    Fsum += prior_quadratic(P, x)
    return H, g, Fsum, parts


def sd48(factor, A):
    X = cho_solve(factor, A.T)
    var = np.sum(A * X.T, axis=1)
    return np.sqrt(np.maximum(var, 0.0))

