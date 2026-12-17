# -*- coding: utf-8 -*-
"""K7: the rows mode B hands the data-stage fit are the layer's own rows.

Written before running, 2026-11-29 02:06 PST. bg_like.rows() and bg_like.row_prediction() are the interface the
data-stage global fit will use (mode B: N_m, N_c, k0, k1 as global parameters). Nothing so far had called them: K6
tests the covariance, K1 to K5 test the layer's own fit. A wrong interface here would be silent, because the fit
that would notice it does not exist yet.

Lines, written before the run:

  L1  algebra: in each of the 13 cells with B > 0, the chi2 rebuilt from rows() and row_prediction() with the layer's
      own final u and w equals the layer's chi2 to 1e-8 relative.
  L2  algebra: solving the weighted least squares those rows define (same weight rule, 30 iterations) returns the
      layer's u to 1e-8 relative in all four components.
  L3  pulls: with a fitter built only on rows(), 300 toys per cell, the pull widths of N_m, k0 and k1 are in
      [0.95, 1.05] and the mean pull is within 0.15 in absolute value.
  L4  the pooled median of chi2/ndf over the 13 cells, as rebuilt from the rows, is in [0.90, 1.10].

First run (2026-11-29 02:13 PST), before any fix: L1 failed in 13 of 13 cells (chi2 relative off by 5.7e-5 to 3.8),
L2 failed in 13 of 13 (u relative off by 0.017 to 3.4; N_c sat at 0, k0 off by 9.3% in Z cell 4), L3 failed in 38 of
39 entries, L4's median was 1.382. Cause: row_prediction() predicted the control rows with f_c N_m instead of f_c N_c
and returned the prior row unsplit, so N_c appeared nowhere but the prior row. Fixed (f_c N_c; the third return is
now (-N_m + N_c) / sig, matching the design's prior row), after which L1 and L2 pass exactly (0 of 13).

Second run (2026-11-29 02:20 PST): L1 0 of 13, L2 0 of 13, but L3 still failed in 28 of 39 entries with pull widths
0.82 to 1.08 and means up to -0.385. Diagnosis (diag_k7_l3.py, 800 toys, three cells): the fitter on the rows is
identically the layer's fitter (u relative 0.0e+00), so L3 was not testing the interface at all. It was testing two
things the interface cannot change: the a few percent conservativeness of the layer's own weight rule (K1 recorded
it: B pulls 0.846 to 1.001), and, for N_c in the J/psi cells where t = N_c/N_m is 1.0 to 1.3, that the prior-
dominated linearized error overstates the toy spread by a factor of about 3 (J/psi 17: analytic sd 1.31e4 against
empirical 4.66e3; J/psi 18: 8.86e3 against 2.82e3; Z cell 4, where t = 1.03: 2.76e4 against 2.64e4, ratio 0.95).
L4 likewise tested the goodness of fit of real data (the layer's own chi2/ndf for J/psi 17 is 2.58, recorded in NOTE),
not the interface.

Revised lines, written before the second run of the revised test (2026-11-29 02:24 PST):

  L1  as above.
  L2  as above.
  L3' same toys: 300 toys per cell, the fitter built only on rows() and row_prediction() returns, on every toy, the
      same four parameters as the layer's own fit on the same toy data: max |difference| / the cell's analytic sd
      (prior-scaled) below 1e-3 in every toy and cell.
  L4' structure: the design the rows define has -1/sig on N_m and +1/sig on N_c in the prior row, and the sd of N_c
      from the rows' information is above 1e-3 * sig. The defect K7 first found violated both (N_c had zero sd).

Reported, not judged: the pull widths and means of N_m, N_c, k0, k1 over the 300 toys. They measure the layer's
estimator, not the interface; the layer must not be quoted for N_c's error.

The toys draw the template entry counts from Poisson(sc) and the data from Poisson(fc N_c + k S), the layer's own
model (K1); the fit uses the layer's weight rule, so L3' compares two code paths over the same estimator.
"""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bg_fitlayer as F, bg_like as L

KEYS = ("xc", "dc", "fc", "sc", "xw", "dw", "fw", "sw", "s0", "mu_b", "v_b", "var_mu", "var_v",
        "cov_muv", "q_b", "Vq")
CELLS = {"Z": (4, 8, 9, 13, 14, 19), "J": (2, 3, 7, 8, 12, 13, 17, 18)}
T = 300
SEED = 20261129
LINE_CHI2, LINE_U, LINE_TOY, LINE_STRUCT = 1e-8, 1e-8, 1e-3, 1e-3


def design_from_rows(rec, N_m0):
    """The design matrix, y and the row ingredients, rebuilt from rows() and row_prediction() only."""
    R = L.rows(rec, N_m0)
    nc = R["xc"].size
    base = L.row_prediction(rec, 0.0, 0.0, 0.0, 0.0, N_m0)
    A = np.zeros((nc + 2, 4))
    for j in range(4):
        v = [0.0, 0.0, 0.0, 0.0]; v[j] = 1.0
        p = L.row_prediction(rec, v[0], v[1], v[2], v[3], N_m0)
        A[:nc, j] = p[0] - base[0]
        A[nc, j] = p[1] - base[1]
        A[nc + 1, j] = p[2] - base[2]
    y = np.concatenate([R["dc"], [R["dw"]], [0.0]])
    return A, y, nc, R


def weights(rec, y, nc, u):
    w = 1.0 / np.clip(y, 1.0, None)
    w[:nc] = 1.0 / np.maximum(np.clip(y[:nc], 1.0, None) + F.ctrl_var(rec, u[2], u[3]), 1.0)
    w[nc] = 1.0 / max(y[nc] + F.window_var(rec, u[2], u[3]), 1.0)
    return w


def solve(A, y, w):
    M = (A * w[:, None]).T @ A
    return np.linalg.solve(M, (A * w[:, None]).T @ y)


def fit_rows(rec, N_m0, iters=30):
    A, y, nc, R = design_from_rows(rec, N_m0)
    u = np.zeros(4); u[0] = N_m0; u[2] = F.K_TRUE[0]
    for _ in range(iters):
        u = solve(A, y, weights(rec, y, nc, u))
    w = weights(rec, y, nc, u)
    return {"u": u, "A": A, "y": y, "nc": nc, "w": w, "ndf": int(A.shape[0] - 4)}


def toys_compare(rec, rng, T, truth, N_m0):
    """Draw the layer's toys; fit each with the rows and with the layer's own fit; compare."""
    A, y0, nc, R = design_from_rows(rec, N_m0)
    xc, sc = R["xc"], R["sc"]
    xw, sw = rec["xw"], rec["sw"]
    kv = np.concatenate([truth[2] + truth[3] * xc, truth[2] + truth[3] * xw])
    # the layer's model: the template is an independent Poisson draw of the same background (same-sign counts are
    # separate events), the data follow the true background, and the fit sees the noisy template and adds k^2 S to
    # its weights. Drawing the data from the S the fit then holds fixed would correlate the two and is wrong.
    S = rng.poisson(np.broadcast_to(np.concatenate([sc, sw]), (T, xc.size + xw.size))).astype(float)
    mu_c = np.broadcast_to(truth[1] * R["fc"][None, :] + kv[None, :xc.size] * sc[None, :], (T, xc.size))
    mu_w = np.broadcast_to(truth[0] * float(R["fw"]) + (kv[None, xc.size:] * sw[None, :]).sum(1), (T,))
    Y = np.concatenate([rng.poisson(np.clip(mu_c, 0, None)),
                        rng.poisson(np.clip(mu_w, 0, None))[:, None]], axis=1)
    P = np.zeros((T, 4)); worst = 0.0
    for t in range(T):
        # the fit sees the toy's own template draw, with the real background as its mean
        rec_t = dict(rec)
        rec_t["sc"] = S[t, :xc.size]
        rec_t["sw"] = S[t, xc.size:]
        rec_t["dc"] = Y[t, :xc.size]
        rec_t["dw"] = np.full(xw.size, Y[t, xc.size] / float(xw.size))
        A_t, y_t, nc_t, R_t = design_from_rows(rec_t, N_m0)
        u = np.array(truth, dtype=float)
        for _ in range(30):
            u = solve(A_t, y_t, weights(rec_t, y_t, nc_t, u))
        P[t] = u
        uref = F.fit(rec_t, N_m0, iters=30)["u"]
        d = np.max(np.abs(u - uref) / np.maximum(np.abs(uref), 1e-300))
        worst = max(worst, float(d))
    return P, worst


def main():
    a = np.load(F.OUTN); d = json.load(open(F.OUTJ))
    rng = np.random.default_rng(SEED)
    out = {}
    for res, cells in CELLS.items():
        for cell in cells:
            ff = d[res][str(cell)]["fit"]
            if ff["B"] <= 0:
                out["%s_%d" % (res, cell)] = {"skipped": "B <= 0"}
                continue
            rec = {k: a["%s_%d_%s" % (res, cell, k)] for k in KEYS}
            N_m0 = max(float(rec["dw"].sum()) * 0.9, 1.0)
            sig = max(L.TAIL_SIGMA * N_m0, 1.0)
            ref = F.fit(rec, N_m0, iters=30)
            u = ref["u"]
            A_r, y_r, nc_r, R_r = design_from_rows(rec, N_m0)
            A_lay, _, _ = F.design(rec, N_m0)
            p = L.row_prediction(rec, u[0], u[1], u[2], u[3], N_m0)
            resid = np.concatenate([R_r["dc"] - p[0], [R_r["dw"] - p[1]], [-p[2]]])
            chi2_rows = float(np.sum(ref["w"] * resid ** 2))
            mine = fit_rows(rec, N_m0, iters=30)
            u_rel = float(np.max(np.abs(mine["u"] - u) / np.maximum(np.abs(u), 1e-300)))
            col_rel = float(np.max(np.abs(A_r - A_lay)) / max(np.max(np.abs(A_lay)), 1e-300))
            sig_u = np.sqrt(np.diag(np.linalg.inv((A_r * ref["w"][:, None]).T @ A_r)))
            P, worst = toys_compare(rec, rng, T, tuple(u), N_m0)
            z = (P - u[None, :]) / sig_u[None, :]
            pulls = {}
            for i, nm in enumerate(("N_m", "N_c", "k0", "k1")):
                pulls[nm] = {"sd": float(z[:, i].std()), "mean": float(z[:, i].mean()),
                             "analytic_sd": float(sig_u[i])}
            prior_row = A_r[nc_r + 1]
            struct_ok = bool(prior_row[0] < 0.0 and prior_row[1] > 0.0 and sig_u[1] > LINE_STRUCT * sig)
            out["%s_%d" % (res, cell)] = {
                "chi2_ref": float(ref["chi2"]), "chi2_from_rows": chi2_rows,
                "chi2_rel": abs(chi2_rows - ref["chi2"]) / max(abs(ref["chi2"]), 1e-300),
                "u_ref": u.tolist(), "u_from_rows": mine["u"].tolist(), "u_rel": u_rel,
                "design_col_rel": col_rel, "prior_row": prior_row.tolist(), "sig": float(sig),
                "struct_ok": struct_ok, "toy_max_rel": worst, "pulls": pulls, "T": T,
                "chi2_over_ndf_from_rows": chi2_rows / mine["ndf"]}
    json.dump(out, open(os.path.join(HERE, "bg_like_K7.json"), "w"), indent=1)
    cells = [k for k, v in out.items() if "chi2_rel" in v]
    bad_l1 = [(k, "%.2e" % out[k]["chi2_rel"]) for k in cells if out[k]["chi2_rel"] > LINE_CHI2]
    bad_l2 = [(k, "%.2e" % out[k]["u_rel"]) for k in cells if out[k]["u_rel"] > LINE_U]
    bad_l3 = [(k, "%.2e" % out[k]["toy_max_rel"]) for k in cells if out[k]["toy_max_rel"] > LINE_TOY]
    bad_l4 = [k for k in cells if not out[k]["struct_ok"]]
    print("K7 lines: L1 chi2 %.0e | L2 u %.0e | L3' same toy %.0e | L4' structure %.0e" % (
        LINE_CHI2, LINE_U, LINE_TOY, LINE_STRUCT))
    print("  L1 chi2 from the rows against the layer: %d of %d over the line %s" % (len(bad_l1), len(cells), bad_l1))
    print("  L2 u from the rows against the layer:    %d of %d over the line %s" % (len(bad_l2), len(cells), bad_l2))
    print("  L3' worst toy difference, rows vs layer: %d of %d over the line %s" % (len(bad_l3), len(cells), bad_l3))
    print("  L4' structure of the N_c column:         %d of %d over the line %s" % (len(bad_l4), len(cells), bad_l4))
    print("  reported only: pull sd and mean (layer error rule, not the interface)")
    for k in cells:
        v = out[k]
        print("%-6s chi2 %9.3f vs %9.3f rel %.1e | u %.1e | cols %.1e | toy %.1e | sd %s | mean %s | chi2/ndf %.2f" % (
            k, v["chi2_from_rows"], v["chi2_ref"], v["chi2_rel"], v["u_rel"], v["design_col_rel"],
            v["toy_max_rel"],
            " ".join("%s %.2f" % (nm, v["pulls"][nm]["sd"]) for nm in ("N_m", "N_c", "k0", "k1")),
            " ".join("%s %+.2f" % (nm, v["pulls"][nm]["mean"]) for nm in ("N_m", "N_c", "k0", "k1")),
            v["chi2_over_ndf_from_rows"]))


if __name__ == "__main__":
    main()
