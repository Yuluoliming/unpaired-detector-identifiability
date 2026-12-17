# -*- coding: utf-8 -*-
"""What the frozen phi binning gives back: the readings of the phi-binned sandbox.

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.

Question.  The data-stage fit (kbase3) sums each cell over phi.  c and s are the first harmonic in phi of the
charge-dependent bias, so their first-order effect averages away and the fit sees them only through second-order
terms: their values, errors and tiers change with the expansion point.  The frozen text bins every statistic in twelve
phi bins of the positive muon (and Z in four classes).  With that binning restored: (1) is the response to c, s
first-order and stable, (2) how well does the data's sample size fix them, (3) what does the data's own modulation
look like against the model's, (4) can the background keep being handled per cell.

Method.
  rows        (cell, phi, class) with at least 100 data pairs; statistics: window mean mass, variance, charge
              statistic Q.  Data: all opposite-sign pairs in the window (signal + background, no subtraction).
              Model: the signal model at B (theta_ref with c = s = 0) and its central differences.
  modulation  every (cell, class, statistic) gets a free offset, so only the phi dependence inside a group is used:
              a, kappa, d, eps, yields and the background's phi-flat part cannot enter.  Parameters: c_g0, s_g0, c_g1,
              s_g1.  Row error: the data's (from its own moments) and the model's sampling error in quadrature.
  flatness    per cell, same-sign window counts against opposite-sign window counts across the twelve phi bins
              (homogeneity chi2, 11 dof), and the opposite-sign control-band counts against the window's.

Known answers: KA1, KA2 (phi_model.py), KA3 (phi_data.py); here
  KA4  a planted modulation: the model at B + one prior of c_g0 (an exact pass, id Bx2+) is given to the modulation
       fit as "data" with the real data's errors and no noise: the fit returns c_g0 = +0.002 within 2 percent and the
       other three within 0.05 of their Fisher errors.  (The response is linear enough over a whole prior.)

Predictions, written before any run (probability):
  L1 (0.8)  the c, s derivatives of the phi-binned rows at A and at B agree: the regression slope of one on the other
            is within 0.97-1.03 for each of the four parameters (Z mean rows; J/psi charge rows).
  L2 (0.7)  the 1 percent and the 10 percent steps agree: slope within 0.98-1.02.
  L3 (0.6 for g0, 0.3 for g1)  one prior away, exact minus linear is below 0.3 data errors in every mean and charge row.
  F1 (0.8)  Fisher (modulation only, data errors): sigma(c_g0), sigma(s_g0) < 1.0e-4   (kbase3: 1.01e-3, 1.37e-3)
  F2 (0.7)  sigma(c_g1), sigma(s_g1) < 3.0e-4                                          (kbase3: 5.07e-3, 2.27e-3)
  F3 (0.6)  all four are below a tenth of their prior width.
  D1 (0.8)  the data's c_g0 from the modulation is within +-1e-3 of zero; kbase3's -3.69e-3 is excluded by more
            than five of the modulation fit's errors.
  D2 (0.7)  at least one of the four differs from zero by more than five of its errors.
  D3 (0.6)  the first harmonic per |eta| group does not describe the Z mean rows: chi2 / dof > 1.5.
  D4 (0.4)  the Z-only and the J/psi-only values agree within 3 sigma of their difference for all four.
  B1 (0.6)  the same-sign share is flat in phi: homogeneity chi2 / 11 < 2 in at least ten of the thirteen cells.
usage: python -B phi_analyse.py -> phi_analysis.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TAG = "_smoke" if os.environ.get("PHI_MODE", "real") == "smoke" else ""
M0 = {"Z": 91.1876, "J": 3.0969}
USE = {"Z": (4, 8, 9, 13, 14), "J": (2, 3, 7, 8, 12, 13, 17, 18)}      # the data-stage fit's cells
NAMES = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
PRIOR = np.array([0.002, 0.15, 0.002, 0.002, 0.002, 0.003, 0.002, 0.15, 0.008, 0.008, 0.008, 0.003])
CS = [2, 3, 8, 9]
STATS = ("mean", "var", "charge")
NMIN = 100


def model_stats(a):
    """sums (..., 6) -> mean x, variance, charge, their sampling errors (weighted sample, n_eff)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        n = a[..., 0]
        mx = a[..., 1] / n
        var = a[..., 2] / n - mx * mx
        ch = a[..., 3] / n
        q2 = a[..., 4] / n
        neff = n * n / a[..., 5]
        e = {"mean": np.sqrt(var / neff), "var": var * np.sqrt(2.0 / neff), "charge": np.sqrt((q2 - ch * ch) / neff)}
    return {"mean": mx, "var": var, "charge": ch}, e, neff


def data_stats(a):
    """os_win (..., 7) -> the three statistics and their errors from the data's own moments."""
    with np.errstate(divide="ignore", invalid="ignore"):
        n = a[..., 0]
        m1, m2, m3, m4 = (a[..., k] / n for k in (1, 2, 3, 4))
        vp = m2 - m1 * m1
        m4c = m4 - 4 * m1 * m3 + 6 * m1 * m1 * m2 - 3 * m1 ** 4
        qb = a[..., 5] / n
        s = {"mean": m1, "var": vp * n / (n - 1.0), "charge": qb}
        e = {"mean": np.sqrt(vp / n), "var": np.sqrt(np.clip(m4c - vp * vp, 0, None) / n),
             "charge": np.sqrt(np.clip(a[..., 6] / n - qb * qb, 0, None) / n)}
    return s, e, n


def load(res):
    z = np.load(os.path.join(HERE, "phi_model_%s%s.npz" % (res, TAG)))
    ids = [str(t) for t in z["ids"]]
    cells = [int(c) for c in z["cells"]]
    sel = [cells.index(c) for c in USE[res]]
    S = {t: z["sums"][i][sel] for i, t in enumerate(ids)}
    d = np.load(os.path.join(HERE, "phi_data.npz"))
    dc = [int(c) for c in d["cells_" + res]]
    dsel = [dc.index(c) for c in USE[res]]
    return S, z["H"], {"os": d["os_win_" + res][dsel], "ss": d["ss_win_" + res][:, dsel],
                       "os_ctrl": d["os_ctrl_" + res][dsel], "ss_ctrl": d["ss_ctrl_" + res][:, dsel]}


def build(res, S, H, D):
    """Flat rows of one resonance: dict of arrays."""
    mB, eB, neff = model_stats(S["B"])
    ds, de, dn = data_stats(D["os"])
    ok = (dn >= NMIN) & (neff >= NMIN)
    der = {}
    for tag, base, hh in (("B", "Bp", H), ("A", "Ap", H), ("s", "Bs", 0.01 * PRIOR)):
        for k in range(12):
            kp, km = "%s%d+" % (base, k), "%s%d-" % (base, k)
            if kp in S:
                p_, m_ = model_stats(S[kp])[0], model_stats(S[km])[0]
                der[(tag, k)] = {st: (p_[st] - m_[st]) / (2.0 * hh[k]) for st in STATS}
    exact = {}
    for k in CS:
        for ss, sg in (("+", 1.0), ("-", -1.0)):
            exact[(k, sg)] = model_stats(S["Bx%d%s" % (k, ss)])[0]
    ncell, nphi, ncls = dn.shape
    ci, pj, cl = np.meshgrid(np.arange(ncell), np.arange(nphi), np.arange(ncls), indexing="ij")
    rows = {"res": [], "stat": [], "cell": [], "phi": [], "cls": [], "y": [], "ed": [], "em": [], "grp": [], "n": [],
            "data": [], "model": []}
    J = {key: [] for key in der}
    X = {key: [] for key in exact}
    for si, st in enumerate(STATS):
        m = ok & np.isfinite(ds[st]) & np.isfinite(mB[st]) & (de[st] > 0)
        rows["res"] += [res] * int(m.sum())
        rows["stat"] += [st] * int(m.sum())
        rows["cell"] += [USE[res][i] for i in ci[m]]
        rows["phi"] += pj[m].tolist()
        rows["cls"] += cl[m].tolist()
        rows["y"] += (ds[st][m] - mB[st][m]).tolist()
        rows["data"] += ds[st][m].tolist()
        rows["model"] += mB[st][m].tolist()
        rows["ed"] += de[st][m].tolist()
        rows["em"] += eB[st][m].tolist()
        rows["n"] += dn[m].tolist()
        rows["grp"] += ["%s|%s|%d|%d" % (res, st, USE[res][i], c) for i, c in zip(ci[m], cl[m])]
        for key in der:
            J[key] += der[key][st][m].tolist()
        for key in exact:
            X[key] += (exact[key][st][m] - mB[st][m]).tolist()
    out = {k: np.array(v) for k, v in rows.items()}
    out["J"] = {key: np.array(v) for key, v in J.items()}
    out["X"] = {key: np.array(v) for key, v in X.items()}
    return out


def cat(a, b):
    out = {k: np.concatenate([a[k], b[k]]) for k in a if k not in ("J", "X")}
    out["J"] = {key: np.concatenate([a["J"][key], b["J"][key]]) for key in a["J"]}
    out["X"] = {key: np.concatenate([a["X"][key], b["X"][key]]) for key in a["X"]}
    return out


def demean(v, w, g, G):
    sw = np.bincount(g, weights=w, minlength=G)
    if v.ndim == 1:
        return v - (np.bincount(g, weights=w * v, minlength=G) / sw)[g]
    return np.stack([demean(v[:, j], w, g, G) for j in range(v.shape[1])], axis=1)


def modfit(R, mask, y=None, err="both", tag="B"):
    """The modulation-only least squares for (c_g0, s_g0, c_g1, s_g1) on the rows `mask`."""
    yy = (R["y"] if y is None else y)[mask]
    e2 = R["ed"][mask] ** 2 + (R["em"][mask] ** 2 if err == "both" else 0.0)
    w = 1.0 / e2
    names, g = np.unique(R["grp"][mask], return_inverse=True)
    G = names.size
    Jm = np.stack([R["J"][(tag, k)][mask] for k in CS], axis=1)
    Jd, yd = demean(Jm, w, g, G), demean(yy, w, g, G)
    F = (Jd * w[:, None]).T @ Jd
    cov = np.linalg.inv(F)
    th = cov @ (Jd.T @ (w * yd))
    r = yd - Jd @ th
    return {"theta": th, "sigma": np.sqrt(np.diag(cov)), "cov": cov, "chi2": float(np.sum(w * r * r)),
            "chi2_null": float(np.sum(w * yd * yd)), "ndf": int(mask.sum() - G - len(CS)), "n_rows": int(mask.sum()),
            "n_groups": int(G), "resid": r, "w": w, "yd": yd, "Jd": Jd}


def chi2_at(R, mask, theta4, err="both"):
    f = modfit(R, mask, err=err)
    r = f["yd"] - f["Jd"] @ np.asarray(theta4, float)
    return float(np.sum(f["w"] * r * r))


def slope(a, b, w):
    return float(np.sum(w * a * b) / np.sum(w * b * b))


def homogeneity(a, b):
    """chi2 that the counts a_j and b_j (two independent Poisson samples over the same bins) have a constant ratio."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = a + b
    p = a.sum() / n.sum()
    keep = n > 0
    return float(np.sum((a[keep] - p * n[keep]) ** 2 / (n[keep] * p * (1 - p)))), int(keep.sum() - 1)


def main():
    kb3 = json.load(open(os.path.join(ROOT, "probes", "2026-12-03_fit_v2", "kbase3.json"), encoding="utf-8"))
    th3, sg3 = np.array(kb3["theta"]), np.array(kb3["sigma"][:12])
    raw, Rr = {}, {}
    for res in ("Z", "J"):
        S, H, D = load(res)
        raw[res] = (S, H, D)
        Rr[res] = build(res, S, H, D)
    R = cat(Rr["Z"], Rr["J"])
    is_z, is_j = R["res"] == "Z", R["res"] == "J"
    st = R["stat"]
    sel = {"Z mean": is_z & (st == "mean"), "J charge": is_j & (st == "charge"),
           "Z mean+charge": is_z & (st != "var"), "J mean+charge": is_j & (st != "var"),
           "all mean+charge": st != "var", "all three": np.ones(st.size, bool)}
    out = {"label": "probe, sandbox; numbers not to be quoted", "n_rows": {k: int(v.sum()) for k, v in sel.items()}}
    print("rows:", out["n_rows"])

    # ---------------------------------------------------------------- R1 linearity of the model's response
    lin = {}
    main_rows = {"Z": sel["Z mean"], "J": sel["J charge"]}
    for k in CS:
        for res in ("Z", "J"):
            m = main_rows[res]
            w = 1.0 / R["ed"][m] ** 2
            dB, dA, dS = R["J"][("B", k)][m], R["J"][("A", k)][m], R["J"][("s", k)][m]
            ex = max(float(np.max(np.abs(R["X"][(k, sg)][m] - sg * PRIOR[k] * dB) / R["ed"][m])) for sg in (1.0, -1.0))
            exall = 0.0
            for res2m in (sel["Z mean+charge"] if res == "Z" else sel["J mean+charge"],):
                exall = max(float(np.max(np.abs(R["X"][(k, sg)][res2m] - sg * PRIOR[k] * R["J"][("B", k)][res2m]) / R["ed"][res2m]))
                            for sg in (1.0, -1.0))
            lin["%s %s" % (NAMES[k], res)] = {"slope_A_on_B": slope(dA, dB, w), "slope_1pct_on_10pct": slope(dS, dB, w),
                                              "rms_response_per_prior_in_data_errors": float(np.sqrt(np.mean((dB * PRIOR[k] / R["ed"][m]) ** 2))),
                                              "exact_minus_linear_one_prior_max": ex, "same_mean_and_charge_rows": exall}
    out["linearity"] = lin
    print("\nR1 linearity (main rows: Z mean, J/psi charge)")
    for k, v in lin.items():
        print("  %-10s slope A/B %.4f  1%%/10%% %.4f  response per prior %.1f data errors (rms)  exact-linear at one prior: %.2f (main rows) %.2f (mean and charge)"
              % (k, v["slope_A_on_B"], v["slope_1pct_on_10pct"], v["rms_response_per_prior_in_data_errors"],
                 v["exact_minus_linear_one_prior_max"], v["same_mean_and_charge_rows"]))

    # ---------------------------------------------------------------- R2 Fisher, R3 the data's modulation
    fits = {}
    print("\nR2/R3 modulation-only fits (c_g0, s_g0, c_g1, s_g1); kbase3: %s +- %s" %
          (" ".join("%+.2e" % th3[k] for k in CS), " ".join("%.2e" % sg3[k] for k in CS)))
    for name, m in sel.items():
        f = modfit(R, m)
        fd = modfit(R, m, err="data")
        c3 = chi2_at(R, m, th3[CS])
        fits[name] = {"theta": f["theta"].tolist(), "sigma": f["sigma"].tolist(), "sigma_data_only": fd["sigma"].tolist(),
                      "chi2": f["chi2"], "ndf": f["ndf"], "chi2_null": f["chi2_null"], "chi2_at_kbase3": c3,
                      "n_rows": f["n_rows"], "n_groups": f["n_groups"],
                      "corr": (f["cov"] / np.outer(f["sigma"], f["sigma"])).tolist()}
        print("  %-16s rows %4d groups %3d  chi2 %8.1f / %4d  (null %9.1f, at kbase3's c,s %10.1f)" % (name, f["n_rows"], f["n_groups"], f["chi2"], f["ndf"], f["chi2_null"], c3))
        print("      value   %s" % "  ".join("%+.3e" % v for v in f["theta"]))
        print("      error   %s   (data only: %s)" % ("  ".join("%.3e" % v for v in f["sigma"]), "  ".join("%.3e" % v for v in fd["sigma"])))
        print("      value/error %s ; error/prior %s" % ("  ".join("%+.1f" % (a / b) for a, b in zip(f["theta"], f["sigma"])),
                                                          "  ".join("%.4f" % (b / PRIOR[k]) for b, k in zip(f["sigma"], CS))))
    out["fits"] = fits
    fz, fj = modfit(R, sel["Z mean+charge"]), modfit(R, sel["J mean+charge"])
    dzj = (fz["theta"] - fj["theta"]) / np.sqrt(fz["sigma"] ** 2 + fj["sigma"] ** 2)
    out["Z_minus_J_in_sigma"] = dzj.tolist()
    print("  Z minus J/psi, in errors of the difference: %s" % "  ".join("%+.1f" % v for v in dzj))

    # per-group chi2 of the joint fit, to see where a first harmonic fails
    fa = modfit(R, sel["all mean+charge"])
    m = sel["all mean+charge"]
    grp = R["grp"][m]
    per = {}
    for gname in np.unique(grp):
        q = grp == gname
        per[gname] = [float(np.sum(fa["w"][q] * fa["resid"][q] ** 2)), int(q.sum())]
    out["per_group_chi2"] = per
    worst = sorted(per.items(), key=lambda kv: -kv[1][0] / max(kv[1][1] - 1, 1))[:10]
    print("  worst groups (chi2 / rows): " + "; ".join("%s %.0f/%d" % (k, v[0], v[1]) for k, v in worst))

    # ---------------------------------------------------------------- KA4 planted modulation
    yplant = R["X"][(2, 1.0)]
    fp = modfit(R, sel["all mean+charge"], y=yplant, err="data")
    ka4 = {"c_g0_over_truth": float(fp["theta"][0] / PRIOR[2]), "others_over_sigma": (fp["theta"][1:] / fp["sigma"][1:]).tolist()}
    out["KA4"] = ka4
    print("\nKA4 planted c_g0 = one prior: returned / truth %.4f ; the other three in their errors %s"
          % (ka4["c_g0_over_truth"], " ".join("%+.3f" % v for v in ka4["others_over_sigma"])))

    # ---------------------------------------------------------------- R4 flatness of the background in phi
    flat = {}
    print("\nR4 flatness in phi (homogeneity chi2 / 11): same-sign window vs opposite-sign window ; OS control bands vs OS window")
    for res in ("Z", "J"):
        D = raw[res][2]
        for i, c in enumerate(USE[res]):
            osw = D["os"][i, :, :, 0].sum(axis=1)
            ssw = D["ss"][0, i, :, :, 0].sum(axis=1)
            ctl = D["os_ctrl"][i].sum(axis=(1, 2))
            c1, n1 = homogeneity(ssw, osw)
            c2, n2 = homogeneity(ctl, osw)
            share = ssw / osw
            flat["%s %d" % (res, c)] = {"ss_vs_os": [c1, n1], "ctrl_vs_window": [c2, n2], "ss_window_pairs": float(ssw.sum()),
                                        "ss_min_per_phi": float(ssw.min()), "ss_over_os": float(ssw.sum() / osw.sum()),
                                        "ss_over_os_rel_spread": float(np.std(share) / np.mean(share)),
                                        "os_window_min_per_phi": float(osw.min()), "os_window_max_per_phi": float(osw.max())}
            print("  %s %2d  SS/OS window %7.1f/%d   ctrl/window %8.1f/%d   SS pairs in window %7.0f (min per phi bin %5.0f)  SS/OS %.4f, spread over phi %.1f%%  OS per phi bin %6.0f-%6.0f"
                  % (res, c, c1, n1, c2, n2, ssw.sum(), ssw.min(), ssw.sum() / osw.sum(), 100 * np.std(share) / np.mean(share), osw.min(), osw.max()))
    out["flatness"] = flat

    # ---------------------------------------------------------------- the phi profiles for the figure
    prof = {}
    for label, res, stat, cells, classes in (("Z class 0 (both |eta|<1.2)", "Z", "mean", USE["Z"], (0,)),
                                              ("Z class 3 (both |eta|>=1.2)", "Z", "mean", USE["Z"], (3,)),
                                              ("Z classes 1, 2 (one each)", "Z", "mean", USE["Z"], (1, 2)),
                                              ("J/psi cells 2, 3, 7, 8", "J", "charge", (2, 3, 7, 8), (0,)),
                                              ("J/psi cells 12, 13, 17, 18", "J", "charge", (12, 13, 17, 18), (0,))):
        m = (R["res"] == res) & (R["stat"] == stat) & np.isin(R["cell"], cells) & np.isin(R["cls"], classes) & sel["all mean+charge"]
        idx = np.flatnonzero(sel["all mean+charge"])
        pos = np.searchsorted(idx, np.flatnonzero(m))
        w = fa["w"][pos]
        yd, fit_part = fa["yd"][pos], (fa["Jd"] @ fa["theta"])[pos]
        ph = R["phi"][m]
        num = np.bincount(ph, weights=w * yd, minlength=12)
        fnum = np.bincount(ph, weights=w * fit_part, minlength=12)
        den = np.bincount(ph, weights=w, minlength=12)
        prof[label] = {"stat": stat, "data_minus_model": (num / den).tolist(), "error": (1 / np.sqrt(den)).tolist(),
                       "first_harmonic_fit": (fnum / den).tolist()}
    out["profiles"] = prof

    # ---------------------------------------------------------------- predictions
    f_all, f_alld = fits["all mean+charge"], fits["all mean+charge"]["sigma_data_only"]
    fzm = fits["Z mean"]
    nflat = sum(1 for v in flat.values() if v["ss_vs_os"][0] / v["ss_vs_os"][1] < 2.0)
    tests = {
        "KA4": bool(abs(ka4["c_g0_over_truth"] - 1) < 0.02 and max(abs(v) for v in ka4["others_over_sigma"]) < 0.05),
        "L1": bool(all(0.97 <= v["slope_A_on_B"] <= 1.03 for v in lin.values())),
        "L2": bool(all(0.98 <= v["slope_1pct_on_10pct"] <= 1.02 for v in lin.values())),
        "L3_g0": bool(all(v["same_mean_and_charge_rows"] < 0.3 for k, v in lin.items() if "_g0" in k)),
        "L3_g1": bool(all(v["same_mean_and_charge_rows"] < 0.3 for k, v in lin.items() if "_g1" in k)),
        "F1": bool(f_alld[0] < 1e-4 and f_alld[1] < 1e-4), "F2": bool(f_alld[2] < 3e-4 and f_alld[3] < 3e-4),
        "F3": bool(all(f_alld[i] / PRIOR[k] < 0.1 for i, k in enumerate(CS))),
        "D1": bool(abs(f_all["theta"][0]) < 1e-3 and abs(f_all["theta"][0] - th3[2]) > 5 * f_all["sigma"][0]),
        "D2": bool(max(abs(a / b) for a, b in zip(f_all["theta"], f_all["sigma"])) > 5),
        "D3": bool(fzm["chi2"] / fzm["ndf"] > 1.5),
        "D4": bool(np.max(np.abs(dzj)) < 3.0),
        "B1": bool(nflat >= 10),
    }
    out["tests"], out["n_cells_flat"] = tests, nflat
    out["kbase3"] = {"theta_cs": th3[CS].tolist(), "sigma_cs": sg3[CS].tolist()}
    print("\n", tests)
    with open(os.path.join(HERE, "phi_analysis%s.json" % TAG), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
