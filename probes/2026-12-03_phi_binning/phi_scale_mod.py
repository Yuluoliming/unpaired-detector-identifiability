# -*- coding: utf-8 -*-
"""Follow-up of phi_analyse.py: what is the phi structure that one first harmonic per |eta| group does not describe?

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.

phi_analyse.py found chi2 2151 / 139 on the Z mean rows after the four c, s, and the worst groups are the two mixed
classes (one muon in each |eta| group).  The correction layer's phi dependence is charge-ODD only:
    q (pT/45) (c cos phi + s sin phi).
For a back-to-back pair of opposite charges that term shifts the mass the same way in class 1 (positive muon in the
barrel) and class 2 (positive muon in the endcap).  A charge-EVEN modulation of the scale,
    A_g -> A_g + alpha_g cos phi + beta_g sin phi          (phi of the muon itself),
does the opposite: it cancels in a same-group back-to-back pair, and in a mixed pair it enters with opposite signs in
the two classes.  For a collinear pair (J/psi) it does not cancel: it moves the mass of that phi bin directly.

This script adds (alpha, beta) for g0 and g1 to the modulation fit, with responses built from the tables' own
derivative with respect to the uniform scale a_g (no new kernel pass):
    J/psi rows                d(row)/d(alpha_g) = d(row)/d(a_g) x cos(phi_bin)   (both muons near the bin's phi)
    Z class 0 and 3 rows      0   (back to back: cos phi+ + cos phi- = 0)
    Z class 1 (pos g0, neg g1)  alpha_g0: +d/da_g0 x cos ;  alpha_g1: -d/da_g1 x cos
    Z class 2 (pos g1, neg g0)  alpha_g0: -d/da_g0 x cos ;  alpha_g1: +d/da_g1 x cos
(beta: sin for cos; phi_bin = the centre of the positive muon's bin).  Approximations: exactly back-to-back (Z) and
exactly collinear (J/psi) pairs, and the bin centre for the bin average.  The Z rows constrain only the differences
alpha_g1 - alpha_g0 and beta_g1 - beta_g0; the J/psi rows constrain all four.

Written before the run (2026-12-03), after phi_analyse.py's output was read:
  S0 (0.7)  the residual phi profiles of class 1 and class 2 (same cell, after the four-parameter fit) are
            anti-correlated: the weighted correlation over the four cells 8, 9, 13, 14 is below -0.5.
  S1 (0.6)  the four scale-modulation parameters lower the joint chi2 (2688.7) by more than 800.
  S2 (0.5)  the Z-only and the J/psi-only values of alpha_g1 - alpha_g0 and beta_g1 - beta_g0 agree within 3 sigma.
  S3 (0.6)  the Z mean rows are still not described: chi2 / dof > 3.
  S4 (0.6)  the same-sign sample's phi distribution differs from the opposite-sign one in the control bands too
            (homogeneity chi2 / 11 > 2 in at least half of the thirteen cells): the non-flat same-sign share of the
            window is a property of the same-sign sample, not of the window.
usage: python -B phi_scale_mod.py -> phi_scale_mod.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import phi_analyse as PA  # noqa: E402

CS = PA.CS
EXTRA = ["alpha_g0", "beta_g0", "alpha_g1", "beta_g1"]


def scale_columns(R):
    """Responses of every row to (alpha_g0, beta_g0, alpha_g1, beta_g1)."""
    phc = -np.pi + (R["phi"] + 0.5) * (np.pi / 6.0)
    cos, sin = np.cos(phc), np.sin(phc)
    da = {0: R["J"][("B", 0)], 1: R["J"][("B", 6)]}
    is_j = R["res"] == "J"
    cls = R["cls"]
    sign = {0: np.where(is_j, 1.0, np.where(cls == 1, 1.0, np.where(cls == 2, -1.0, 0.0))),
            1: np.where(is_j, 1.0, np.where(cls == 1, -1.0, np.where(cls == 2, 1.0, 0.0)))}
    cols = []
    for g in (0, 1):
        cols += [da[g] * sign[g] * cos, da[g] * sign[g] * sin]
    return np.stack(cols, axis=1)


def fit(R, mask, cols_extra=None, which=(0, 1, 2, 3)):
    e2 = R["ed"][mask] ** 2 + R["em"][mask] ** 2
    w = 1.0 / e2
    names, g = np.unique(R["grp"][mask], return_inverse=True)
    G = names.size
    Jm = np.stack([R["J"][("B", k)][mask] for k in CS], axis=1)
    if cols_extra is not None:
        Jm = np.concatenate([Jm, cols_extra[mask][:, list(which)]], axis=1)
    Jd, yd = PA.demean(Jm, w, g, G), PA.demean(R["y"][mask], w, g, G)
    F = (Jd * w[:, None]).T @ Jd
    cov = np.linalg.pinv(F, rcond=1e-10)
    th = cov @ (Jd.T @ (w * yd))
    r = yd - Jd @ th
    return {"theta": th, "sigma": np.sqrt(np.diag(cov)), "cov": cov, "chi2": float(np.sum(w * r * r)),
            "ndf": int(mask.sum() - G - np.linalg.matrix_rank(F)), "resid": r, "w": w, "rank": int(np.linalg.matrix_rank(F)),
            "npar": int(Jm.shape[1])}


def main():
    raw, Rr = {}, {}
    for res in ("Z", "J"):
        S, H, D = PA.load(res)
        raw[res] = D
        Rr[res] = PA.build(res, S, H, D)
    R = PA.cat(Rr["Z"], Rr["J"])
    st, is_z, is_j = R["stat"], R["res"] == "Z", R["res"] == "J"
    mc = st != "var"
    sel = {"all": mc, "Z": mc & is_z, "J": mc & is_j, "Z mean": is_z & (st == "mean"), "J mean": is_j & (st == "mean")}
    X = scale_columns(R)
    out = {"label": "probe, sandbox; numbers not to be quoted"}

    # ---- S0: class 1 against class 2 after the four-parameter fit
    f4 = fit(R, sel["all"])
    idx = np.flatnonzero(sel["all"])
    res_full = np.full(R["y"].size, np.nan)
    res_full[idx] = f4["resid"]
    wt_full = np.full(R["y"].size, np.nan)
    wt_full[idx] = f4["w"]
    num = den1 = den2 = 0.0
    percell = {}
    for c in (8, 9, 13, 14):
        prof = {}
        for cl in (1, 2):
            m = is_z & (st == "mean") & (R["cell"] == c) & (R["cls"] == cl)
            o = np.argsort(R["phi"][m])
            prof[cl] = (R["phi"][m][o], res_full[m][o], wt_full[m][o])
        common = np.intersect1d(prof[1][0], prof[2][0])
        a = np.array([prof[1][1][prof[1][0] == p][0] for p in common])
        b = np.array([prof[2][1][prof[2][0] == p][0] for p in common])
        wa = np.array([prof[1][2][prof[1][0] == p][0] for p in common])
        wb = np.array([prof[2][2][prof[2][0] == p][0] for p in common])
        ww = np.sqrt(wa * wb)
        num += float(np.sum(ww * a * b))
        den1 += float(np.sum(ww * a * a))
        den2 += float(np.sum(ww * b * b))
        percell[str(c)] = float(np.sum(ww * a * b) / np.sqrt(np.sum(ww * a * a) * np.sum(ww * b * b)))
    corr = num / np.sqrt(den1 * den2)
    out["S0_corr_class1_class2"] = {"pooled": corr, "per_cell": percell}
    print("S0 residual profiles of class 1 against class 2 (Z mean rows): pooled correlation %+.3f ; per cell %s"
          % (corr, {k: round(v, 3) for k, v in percell.items()}))

    # ---- S1 to S3: the scale modulation
    print("\nfits with the charge-even scale modulation added (alpha, beta per group)")
    fits = {}
    for name in ("all", "Z", "J", "Z mean", "J mean"):
        m = sel[name]
        a = fit(R, m)
        if name.startswith("Z"):
            # only the differences are constrained: fit d_alpha = alpha_g1 - alpha_g0 and d_beta with g0 fixed at 0
            b = fit(R, m, X, which=(2, 3))
            labels = ["alpha_g1-alpha_g0", "beta_g1-beta_g0"]
        else:
            b = fit(R, m, X)
            labels = EXTRA
        fits[name] = {"chi2_4": a["chi2"], "ndf_4": a["ndf"], "chi2_with_scale": b["chi2"], "ndf_with_scale": b["ndf"],
                      "cs": b["theta"][:4].tolist(), "cs_sigma": b["sigma"][:4].tolist(), "extra_names": labels,
                      "extra": b["theta"][4:].tolist(), "extra_sigma": b["sigma"][4:].tolist(), "cov": b["cov"].tolist()}
        print("  %-7s chi2 %8.1f / %3d  ->  %8.1f / %3d   (drop %7.1f)" % (name, a["chi2"], a["ndf"], b["chi2"], b["ndf"], a["chi2"] - b["chi2"]))
        print("      c, s    %s  +- %s" % (" ".join("%+.3e" % v for v in b["theta"][:4]), " ".join("%.2e" % v for v in b["sigma"][:4])))
        print("      %s" % "  ".join("%s %+.3e +- %.2e (%+.1f)" % (n_, v, s_, v / s_) for n_, v, s_ in zip(labels, b["theta"][4:], b["sigma"][4:])))
    out["fits"] = fits
    fj, fz = fits["J"], fits["Z"]
    cj = np.array(fj["cov"])[4:, 4:]
    dj = np.array([fj["extra"][2] - fj["extra"][0], fj["extra"][3] - fj["extra"][1]])
    ej = np.sqrt(np.array([cj[2, 2] + cj[0, 0] - 2 * cj[0, 2], cj[3, 3] + cj[1, 1] - 2 * cj[1, 3]]))
    dz, ez = np.array(fz["extra"]), np.array(fz["extra_sigma"])
    pull = (dz - dj) / np.sqrt(ez ** 2 + ej ** 2)
    out["differences"] = {"Z": dz.tolist(), "Z_err": ez.tolist(), "J": dj.tolist(), "J_err": ej.tolist(), "pull": pull.tolist()}
    print("\n  alpha_g1 - alpha_g0:  Z %+.3e +- %.2e   J/psi %+.3e +- %.2e   (%+.1f sigma)" % (dz[0], ez[0], dj[0], ej[0], pull[0]))
    print("  beta_g1  - beta_g0 :  Z %+.3e +- %.2e   J/psi %+.3e +- %.2e   (%+.1f sigma)" % (dz[1], ez[1], dj[1], ej[1], pull[1]))

    # ---- S4: same-sign against opposite-sign in the control bands
    print("\nS4 same-sign vs opposite-sign phi distributions in the CONTROL bands (homogeneity chi2 / 11); role 0 vs role 1 of the same-sign pairs in the window")
    s4, nbad = {}, 0
    for res in ("Z", "J"):
        D = raw[res]
        for i, c in enumerate(PA.USE[res]):
            osc = D["os_ctrl"][i].sum(axis=(1, 2))
            ssc = D["ss_ctrl"][0, i].sum(axis=(1, 2))
            c1, n1 = PA.homogeneity(ssc, osc)
            ss0 = D["ss"][0, i, :, :, 0].sum(axis=1)
            ss1 = D["ss"][1, i, :, :, 0].sum(axis=1)
            osw = D["os"][i, :, :, 0].sum(axis=1)
            c2, n2 = PA.homogeneity(0.5 * (ss0 + ss1), osw)          # both roles, half weight (variance overstated)
            s4["%s %d" % (res, c)] = {"ss_ctrl_vs_os_ctrl": [c1, n1], "ss_both_roles_vs_os_window": [c2, n2]}
            nbad += c1 / n1 > 2.0
            print("  %s %2d   control bands %7.1f/%d    window, both roles averaged %7.1f/%d" % (res, c, c1, n1, c2, n2))
    out["S4"] = s4
    zm = fits["Z mean"]
    tests = {"S0": bool(corr < -0.5), "S1": bool(fits["all"]["chi2_4"] - fits["all"]["chi2_with_scale"] > 800),
             "S2": bool(np.max(np.abs(pull)) < 3.0), "S3": bool(zm["chi2_with_scale"] / zm["ndf_with_scale"] > 3.0),
             "S4": bool(nbad >= 7)}
    out["tests"], out["n_cells_control_not_flat"] = tests, int(nbad)
    print("\n", tests)
    with open(os.path.join(HERE, "phi_scale_mod.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
