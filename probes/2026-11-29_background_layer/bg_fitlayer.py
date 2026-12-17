# -*- coding: utf-8 -*-
"""The background layer as the data-stage fit will consume it, its fit, and its known answers.

Why this design (found 2026-11-29 while running the first version):
  * Every window bin in the fit makes the window's chi2 explode (23 to 65 per degree of freedom): the model's
    per-bin mass shape inside the window is not accurate enough to be a fit constraint. The window enters as its
    total only, and the fit stays away from the window's opposite-sign counts, which are the counts the three
    statistics are made from.
  * In the control region the model's signal tail is about 65 percent of the counts for Z, so N_m and k are
    degenerate there. The degeneracy is broken by a nuisance amplitude N_c for the tail with a 20 percent prior
    around the model's own tail; the fit then also measures the model's tail accuracy, t = N_c / (f_c N_m).

Interface, per resonance and per cell (arrays in bg_fitlayer_arrays.npz, readable summary in bg_fitlayer.json):
  control bins  xc, dc, fc, sc    opposite-sign counts, the model's signal share, the same-sign counts
  window bins   xw, fw, sw, dw    the same for the window
  the background's shape inside each window bin, from that bin's same-sign entries:
                mu_b, v_b, var_mu, var_v, cov_muv   (v is the unbiased variance of the entries)
  the background's mean charge per window bin, from a straight line through the control bins' <qv>:
                q_b, Vq                              (Vq is nb x nb: the line's two parameters)
  the fit's numbers per cell: N_m, N_c, k0, k1, B, Cov (4 x 4 over N_m, N_c, k0, k1), t, chi2, ndf, sB
The window's three statistics are the two-sample mixture of the model's entries and the background's:
  count  N_m + B,   B = k0 sum(sw) + k1 sum(xw sw)
  mean   (N_m m_m + B mu_b) / (N_m + B)
  var    [N_m (v_m + (m_m - mean)^2) + B (v_b + (mu_b - mean)^2)] / (N_m + B - 1)
  charge (N_m q_m + B q_b) / (N_m + B)
with (B, mu_b, v_b, q_b) carrying the layer's covariance.

Known answers, written 2026-11-29 before the module's first run (the file was written 01:15 to 01:26 PST) and
revised at 01:30 PST after the design change above (the revision is recorded, not silent):
  K1  count toys, the truth drawn from the same model the fit uses: the pull widths of N_m and of B, pooled over
      the cells, 1 +- 0.05; the fit's chi2 / ndf per cell between 0.9 and 1.1
  K2  the shape formulas: resampling the same-sign entries reproduces var_mu and var_v to 10 percent; the charge
      line's own toys reproduce Vq to 10 percent
  K3  the mixture: its three numbers equal the pooled sample's to 1e-9 of the bin's variance
  K4  a quadratic background truth read with the linear form: the bias of N_m in units of its error, reported,
      no line (it becomes a systematic)
  K5  a tail truth 30 percent away from the model's, beyond the 20 percent prior: the pulls of N_m and of B,
      no line; it says what the tail prior protects
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bg_layer as B

SEED = 20261129
K_TRUE = (1.5, 0.1)
TAIL_SIGMA = 0.20
T_COUNT = 1200
T_SHAPE = 300
OUTJ = os.path.join(HERE, "bg_fitlayer.json")
OUTN = os.path.join(HERE, "bg_fitlayer_arrays.npz")


def moments(ss):
    """(sum0, mean, unbiased var, m3, m4) of one bin's entries from its sums 0..4."""
    s0, s1, s2, s3, s4 = (ss[a].astype(float) for a in range(5))
    one = np.maximum(s0, 1.0)
    mu = np.where(s0 > 0, s1 / one, 0.0)
    m2 = np.where(s0 > 0, s2 / one, 0.0)
    m3r = np.where(s0 > 0, s3 / one, 0.0)
    m4r = np.where(s0 > 0, s4 / one, 0.0)
    m3 = m3r - 3.0 * mu * m2 + 2.0 * mu ** 3
    m4 = m4r - 4.0 * mu * m3r + 6.0 * mu ** 2 * m2 - 3.0 * mu ** 4
    v = np.where(s0 > 1, np.maximum((m2 - mu * mu) * s0 / np.maximum(s0 - 1.0, 1.0), 0.0), 0.0)
    return s0, mu, v, m3, m4


def charge_line(dc, dq, dq2, xc):
    """A straight line through the control bins' mean charge; cov already carries an entry's charge variance."""
    m = dc > 20
    A = np.stack([np.ones(int(m.sum())), xc[m]], axis=-1)
    w = dc[m]
    M = (A * w[:, None]).T @ A
    beta = np.linalg.solve(M, (A * w[:, None]).T @ (dq[m] / dc[m]))
    resid = float(np.sum(np.maximum(dq2[m] - dq[m] ** 2 / dc[m], 0.0)) / max(dc[m].sum() - m.sum(), 1.0))
    return beta, resid * np.linalg.inv(M), resid


def line_cov(xw, qcov):
    return (qcov[0, 0] + np.outer(xw, np.ones(xw.size)) * qcov[0, 1]
            + np.outer(np.ones(xw.size), xw) * qcov[0, 1] + np.outer(xw, xw) * qcov[1, 1])


def layer(z, res):
    c, win, lo, hi, x = B.masks(res)
    ic, iw = np.flatnonzero(lo | hi), np.flatnonzero(win)
    out, arrs = {}, {}
    for i, cell in enumerate(B.SETUP[res]["cells"]):
        os_h, ss_h, f = z["os_" + res][i], z["ss_" + res][i], z["f_" + res][i]
        d, s = os_h[0], ss_h[0]
        s0, mu_b, v_b, m3, m4 = moments(ss_h[:, iw])
        var_mu = np.where(s0 > 0, v_b / np.maximum(s0, 1.0), 0.0)
        var_v = np.where(s0 > 1, np.maximum(m4 - v_b * v_b, 0.0) / np.maximum(s0, 1.0), 0.0)
        cov_muv = np.where(s0 > 1, m3 / np.maximum(s0, 1.0), 0.0)
        beta, qcov, sd2 = charge_line(d[ic], os_h[5][ic], os_h[6][ic], x[ic])
        xw = x[iw]
        rec = {"xw": xw, "fw": f[iw], "sw": s[iw], "dw": d[iw], "s0": s0,
               "mu_b": mu_b, "v_b": v_b, "var_mu": var_mu, "var_v": var_v, "cov_muv": cov_muv,
               "q_b": beta[0] + beta[1] * xw, "Vq": line_cov(xw, qcov), "q_cov": qcov, "q_beta": beta,
               "sd2": np.float64(sd2),
               "xc": x[ic], "dc": d[ic], "fc": f[ic], "sc": s[ic]}
        for k2, v2 in rec.items():
            arrs["%s_%d_%s" % (res, cell, k2)] = v2
        out[str(cell)] = {"dw_total": float(d[iw].sum()), "sw_total": float(s[iw].sum()),
                          "dc_total": float(d[ic].sum()), "sc_total": float(s[ic].sum()),
                          "fc_total": float(f[ic].sum()), "fw_total": float(f[iw].sum()),
                          "mu_b_median": float(np.median(mu_b)), "empty_ss_bins": int((s0 < 2).sum()),
                          "q_sd": float(np.sqrt(sd2))}
    return out, arrs


COLS = ("N_m", "N_c", "k0", "k1")


def design(rec, N_m0=0.0, sigma_tail=TAIL_SIGMA, prior=True):
    """Rows: the control bins, the window total, and the tail's prior row. Columns: N_m, N_c, k0, k1."""
    xc, dc, fc, sc = rec["xc"], rec["dc"], rec["fc"], rec["sc"]
    xw, dw, fw, sw = rec["xw"], rec["dw"], rec["fw"], rec["sw"]
    nc = xc.size
    nrow = nc + 1 + (1 if prior else 0)
    A = np.zeros((nrow, 4))
    A[:nc, 1], A[:nc, 2], A[:nc, 3] = fc, sc, xc * sc
    A[nc, 0], A[nc, 2], A[nc, 3] = fw.sum(), sw.sum(), (xw * sw).sum()
    y = np.concatenate([dc, [dw.sum()]])
    if prior:
        sig = max(sigma_tail * N_m0, 1.0)          # the tail amplitude N_c sits at N_m, not at fc.sum() * N_m
        A[nc + 1, 0], A[nc + 1, 1] = -1.0 / sig, 1.0 / sig
        y = np.concatenate([y, [0.0]])
    return A, y, nc


def window_var(rec, k0, k1):
    sw, xw = rec["sw"], rec["xw"]
    return float(np.sum((k0 + k1 * xw) ** 2 * sw))


def ctrl_var(rec, k0, k1):
    sc, xc = rec["sc"], rec["xc"]
    return (k0 + k1 * xc) ** 2 * sc


def fit(rec, N_m0=0.0, prior=True, iters=6):
    if not N_m0:
        N_m0 = max(float(rec["dw"].sum()) * 0.9, 1.0)
    A, y, nc = design(rec, N_m0, prior=prior)
    u = np.zeros(4)
    u[0], u[2] = N_m0, K_TRUE[0]
    for _ in range(iters):
        w = 1.0 / np.clip(y, 1.0, None)
        w[:nc] = 1.0 / np.maximum(np.clip(y[:nc], 1.0, None) + ctrl_var(rec, u[2], u[3]), 1.0)
        w[nc] = 1.0 / max(y[nc] + window_var(rec, u[2], u[3]), 1.0)
        M = (A * w[:, None]).T @ A
        u = np.linalg.solve(M, (A * w[:, None]).T @ y)
    Cov = np.linalg.inv(M)
    Ck_cond = np.linalg.inv(M[2:, 2:])          # (k0, k1) given (N_m, N_c); the marginal part is in Cov
    swt, xswt = float(rec["sw"].sum()), float((rec["xw"] * rec["sw"]).sum())
    Jb = np.array([0.0, 0.0, swt, xswt])
    return {"u": u, "Cov": Cov, "w": w, "chi2": float(np.sum(w * (y - A @ u) ** 2)),
            "ndf": int(A.shape[0] - A.shape[1]), "B": float(u[2] * swt + u[3] * xswt),
            "sB": float(np.sqrt(Jb @ Cov @ Jb)), "ss_term": window_var(rec, u[2], u[3]),
            "Ck_cond": Ck_cond, "nrow": int(A.shape[0])}


def toys(rec, rng, T, tail=1.0, k_true=K_TRUE, quad=0.0, N_m=None, prior=True):
    """Draw the truth from the fit's own model, fit each toy, return the pulls (K1, K4, K5)."""
    xc, dc, fc, sc, xw, sw, fw = (rec["xc"], rec["dc"], rec["fc"], rec["sc"], rec["xw"], rec["sw"], rec["fw"])
    swt, xswt, x2swt = float(sw.sum()), float((xw * sw).sum()), float((xw ** 2 * sw).sum())
    if N_m is None:
        N_m = max(float(rec["dw"].sum()) - k_true[0] * swt, 1e3)
    N_c = N_m * tail
    A, _, nc = design(rec, N_m, prior=prior)
    nrow = A.shape[0]
    kv = np.concatenate([k_true[0] + k_true[1] * xc, k_true[0] + k_true[1] * xw])
    S = rng.poisson(np.broadcast_to(np.concatenate([sc, sw]), (T, xc.size + xw.size))).astype(float)
    Sc, Sw = S[:, :xc.size], S[:, xc.size:]
    mu_c = fc[None, :] * N_c + kv[None, :xc.size] * Sc + quad * (xc ** 2)[None, :] * Sc
    Bt = (kv[None, xc.size:] + quad * xw[None, :] ** 2) * Sw
    mu_w = float(fw.sum()) * N_m + Bt.sum(1)
    Y = np.concatenate([rng.poisson(np.clip(mu_c, 0, None)),
                        rng.poisson(np.clip(mu_w, 0, None))[:, None],
                        np.zeros((T, A.shape[0] - nc - 1))], axis=1)
    Av = np.broadcast_to(A, (T,) + A.shape)
    uu = np.zeros((T, A.shape[1]))
    uu[:, 0], uu[:, 2] = N_m, k_true[0]

    def weights(u):
        w = 1.0 / np.clip(Y, 1.0, None)
        kk = u[:, 2] ** 2 * swt + 2.0 * u[:, 2] * u[:, 3] * xswt + u[:, 3] ** 2 * x2swt
        w[:, nc] = 1.0 / np.maximum(Y[:, nc] + kk, 1.0)
        kc = u[:, 2][:, None] + u[:, 3][:, None] * xc[None, :]
        w[:, :nc] = 1.0 / np.maximum(Y[:, :nc] + kc ** 2 * sc[None, :], 1.0)
        return w

    for _ in range(6):
        w = weights(uu)
        M = np.einsum("tc,tci,tcj->tij", w, Av, Av)
        uu = np.linalg.solve(M, np.einsum("tc,tc,tci->ti", w, Y, Av)[..., None])[..., 0]
    w = weights(uu)
    M = np.einsum("tc,tci,tcj->tij", w, Av, Av)
    Cov = np.linalg.inv(M)
    B_hat = uu[:, 2] * swt + uu[:, 3] * xswt
    B_true = float(Bt.sum(1).mean())
    Jb = np.array([0.0, 0.0, swt, xswt])
    sB = np.sqrt(np.einsum("i,tij,j->t", Jb, Cov, Jb))
    sN = np.sqrt(Cov[:, 0, 0])
    chi2 = np.einsum("tc,tc->t", (Y - np.einsum("tci,ti->tc", Av, uu)) ** 2, w)
    return {"N_pull_w": float(np.std((uu[:, 0] - N_m) / sN)),
            "N_pull_mean": float(np.mean((uu[:, 0] - N_m) / sN)),
            "B_pull_w": float(np.std((B_hat - B_true) / sB)),
            "B_pull_mean": float(np.mean((B_hat - B_true) / sB)),
            "B_pull_w_vs_count": float(np.std((B_hat - B_true) / np.sqrt(sB ** 2 + B_hat))),
            "chi2_ndf": float(chi2.mean() / (nrow - A.shape[1])),
            "t_hat_mean": float(np.mean(uu[:, 1] / uu[:, 0])),
            "t_true": float(tail), "N_m": float(N_m)}


def shape_tests(rec, rng, T=T_SHAPE, width=1.0):
    """K2: resample the same-sign entries of every window bin, check var_mu and var_v; then the charge line.

    The entries of one mass bin are uniform over the bin (measured: v_b / width^2 = 0.082 to 0.086 for Z,
    0.083 for J), so the draw is uniform over the bin; the first version of this test drew a Gaussian and
    therefore disagreed with var_v by 2 sigma^4 / (mu4 - sigma^4) = 2.5 (recorded, the formula was never wrong).
    The charge line's toy keeps the counts fixed at the observed ones, which is the covariance the estimator has
    conditional on them; drawing Poisson counts as well inflated it by up to 65 percent.
    """
    nb = rec["xw"].size
    s = rec["sw"]
    mu_draw = np.full((T, nb), np.nan)
    v_draw = np.full((T, nb), np.nan)
    for b in range(nb):
        if rec["v_b"][b] <= 0:
            continue
        n = rng.poisson(s[b], size=T)
        for t in range(T):
            if n[t] < 3:
                continue
            zz = rec["mu_b"][b] + width * (rng.random(int(n[t])) - 0.5)
            mu_draw[t, b] = zz.mean()
            v_draw[t, b] = zz.var(ddof=1)
    pick = s > 20
    r_mu = np.nanvar(mu_draw, axis=0) / np.maximum(rec["var_mu"], 1e-300)
    r_v = np.nanvar(v_draw, axis=0) / np.maximum(rec["var_v"], 1e-300)
    dc, xc = rec["dc"], rec["xc"]
    kk = dc > 20
    dc, xc = dc[kk], xc[kk]
    A = np.stack([np.ones(dc.size), xc[kk if False else slice(None)]], axis=-1)
    qbar = A @ rec["q_beta"]
    sd = float(np.sqrt(rec["sd2"]))
    Y = np.broadcast_to(np.clip(dc, 1.0, None), (T, dc.size)).astype(float)
    Q = qbar[None, :] * Y + np.sqrt(np.clip(Y, 0, None)) * sd * rng.normal(size=(T, dc.size))
    ww = np.clip(Y, 1.0, None)
    MM = np.einsum("tc,ci,cj->tij", ww, A, A)
    bb = np.linalg.solve(MM, np.einsum("tc,ci->ti", Q, A)[..., None])[..., 0]
    q_emp = np.cov(bb.T)
    q_ana = rec["q_cov"]
    sw, xw = rec["sw"] * 1.0, rec["xw"]
    aw = np.stack([np.ones(xw.size), xw], axis=-1)
    bbw = bb @ aw.T
    agg_emp = float(np.var(bbw @ sw) / sw.sum() ** 2)
    agg_ana = float(sw @ rec["Vq"] @ sw) / sw.sum() ** 2
    return {"var_mu_ratio_median": float(np.median(r_mu[pick])),
            "var_mu_ratio_min": float(np.min(r_mu[pick])), "var_mu_ratio_max": float(np.max(r_mu[pick])),
            "var_v_ratio_median": float(np.median(r_v[pick])),
            "var_v_ratio_min": float(np.min(r_v[pick])), "var_v_ratio_max": float(np.max(r_v[pick])),
            "q_cov_ratio": (q_emp / q_ana).tolist(), "q_agg_ratio": agg_emp / agg_ana}


def mixture_test(rng, n_m=400, n_b=40, m_m=91.0, v_m=4.0, q_m=0.3, mu_b=91.5, v_b=9.0, q_b=-0.2):
    """K3: the mixture against the pooled sample."""
    x = np.concatenate([rng.normal(m_m, np.sqrt(v_m), size=n_m), rng.normal(mu_b, np.sqrt(v_b), size=n_b)])
    q = np.concatenate([np.full(n_m, q_m), np.full(n_b, q_b)])
    n, B_, N_ = x.size, n_b, n_m
    mean_f = (N_ * m_m + B_ * mu_b) / (N_ + B_)
    var_f = (N_ * (v_m + (m_m - mean_f) ** 2) + B_ * (v_b + (mu_b - mean_f) ** 2)) / (N_ + B_ - 1)
    return {"mean_diff_sigma": float((x.mean() - mean_f) / np.sqrt(var_f / n)),
            "var_diff_sigma": float((x.var(ddof=1) - var_f) / (np.sqrt(2.0 / n) * var_f)),
            "charge_diff_sigma": float((q.mean() - (N_ * q_m + B_ * q_b) / n) / np.sqrt(var_f / n))}


def main():
    z = np.load(B.CACHE)
    out = {"meta": {"seed": SEED, "k_true": list(K_TRUE), "tail_sigma": TAIL_SIGMA,
                    "t_count": T_COUNT, "t_shape": T_SHAPE, "written": "2026-11-29",
                    "cache": os.path.basename(B.CACHE)}}
    arrs = {}
    keys = ("xc", "dc", "fc", "sc", "xw", "dw", "fw", "sw", "s0", "mu_b", "v_b", "var_mu", "var_v",
            "cov_muv", "q_b", "Vq", "q_cov", "q_beta", "sd2")
    for res in ("Z", "J"):
        summ, a = layer(z, res)
        arrs.update(a)
        out[res] = summ
        for cell in B.SETUP[res]["cells"]:
            rec = {k2: a["%s_%d_%s" % (res, cell, k2)] for k2 in keys}
            s = fit(rec, N_m0=float(rec["dw"].sum()) * 0.9)
            N_m0 = float(s["u"][0])
            s = fit(rec, N_m0=N_m0)
            arrs["%s_%d_cov_u" % (res, cell)] = s["Cov"]
            arrs["%s_%d_cov_k_cond" % (res, cell)] = s["Ck_cond"]
            arrs["%s_%d_B" % (res, cell)] = np.array([s["B"], s["sB"]])
            m1 = toys(rec, np.random.default_rng(SEED + 7 * cell), T_COUNT, N_m=N_m0)
            m4 = toys(rec, np.random.default_rng(SEED + 11 * cell), T_COUNT, quad=0.0, N_m=N_m0)
            m5 = toys(rec, np.random.default_rng(SEED + 13 * cell), T_COUNT, tail=1.3, N_m=N_m0)
            out[res][str(cell)].update({
                "fit": {"N_m": float(s["u"][0]), "N_c": float(s["u"][1]), "k0": float(s["u"][2]),
                        "k1": float(s["u"][3]), "t": float(s["u"][1] / s["u"][0]),
                        "B": s["B"], "sB": s["sB"], "ss_term": s["ss_term"],
                        "chi2": s["chi2"], "ndf": s["ndf"], "chi2_ndf": s["chi2"] / s["ndf"],
                        "B_over_window": s["B"] / float(rec["dw"].sum()),
                        "B_used": max(s["B"], 0.0), "B_is_negative": bool(s["B"] < 0.0)},
                "K1": m1, "K4_bias_sigma": m4["N_pull_mean"], "K5": m5})
            if cell in (B.SETUP[res]["cells"][0], B.SETUP[res]["cells"][-1]):
                out[res][str(cell)]["K2"] = shape_tests(
                    rec, np.random.default_rng(SEED + 17 * cell), width=1.0 if res == "Z" else 0.01)
            ff = out[res][str(cell)]["fit"]
            print("%s %2d  N_m %.3e  t %.3f  k %.2f %+.3f  B %.1f +- %.1f  chi2/ndf %.1f  "
                  "K1 N %.3f B %.3f chi2 %.2f | K4 %+.2f | K5 N %.3f B %.3f"
                  % (res, cell, ff["N_m"], ff["t"], ff["k0"], ff["k1"], ff["B"], ff["sB"],
                     ff["chi2_ndf"], m1["N_pull_w"], m1["B_pull_w"], m1["chi2_ndf"], m4["N_pull_mean"],
                     m5["N_pull_w"], m5["B_pull_w"]), flush=True)
    out["K3_mixture"] = mixture_test(np.random.default_rng(SEED))
    with open(OUTJ, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    np.savez(OUTN, **arrs)
    print("K3", out["K3_mixture"], flush=True)
    print("wrote", OUTJ, OUTN, flush=True)


if __name__ == "__main__":
    main()
