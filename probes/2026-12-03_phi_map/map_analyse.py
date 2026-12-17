# -*- coding: utf-8 -*-
"""Why do the Z rows in phi not close?  Is information missing, or is the family too small?   (run 2)

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.

The most general model of the kind the correction layer belongs to: every muon's residual is shifted by
    E[eta bin, phi bin]  +  q (pT / 45) O[eta bin, phi bin]
(8 signed eta bins x 12 phi bins, 96 + 96 numbers): E is the charge-even part (a scale that depends on eta and phi),
O the charge-odd part (a curvature offset, proportional to pT as in the kernel's own map).  The layer's c and s are
the special case  O = c_g cos phi + s_g sin phi  with one (c_g, s_g) for |eta| < 1.2 and one for |eta| >= 1.2, E = 0.

Rows: Z pairs in bins of (eta+, phi+, eta-, phi-), at least 100 data pairs and 100 effective model pairs; the
statistic is the window mean mass, data minus model at B (theta_ref with c = s = 0).  A free offset for every
(eta+, eta-, phi- minus phi+) group, so only the phi dependence inside a group is used.  A row responds to the map as
    D_g / 2 x ( E[+] + f+ O[+] + E[-] - f- O[-] ),
D_g = d(row mean) / d(uniform shift of both muons) from the model (averaged over the group), f+- = the row's mean
generator pT / 45 of the positive and the negative muon (model).
The ladder, all on the same rows with the same offsets:
  F0   nothing
  F1   the family: c, s of the two |eta| groups (4 parameters; the model's own derivatives)
  F2   c, s of the four |eta| groups (8)
  FL   the strength of the simulation's own map (1): data - model = lambda x (model with the map - model without)
  FL1  lambda and the family (5);   FL2  lambda and the four groups (9)
  F3   the general per-muon map;    FL3  the general map and lambda
Then: how many directions of the map the data fix (the frozen rule: the data's error at most a third of the prior;
scale of an entry: 2e-3 for E, the layer's 2e-3 / 8e-3 for O inside / beyond |eta| = 1.2), how many differ from zero
by more than three of their errors, and the first and second harmonic of O in each eta bin.

Run 1 (map_analysis_run1_no_pt_factor.json; the map was one number per (charge, eta, phi) without the pT factor):
  F0 20153.0 / 3599;  F1 15563.2;  F2 12418.4;  FL 12807.6 (lambda -0.786 +- 0.009);  FL1 10119.8;  F3 4715.8 / 3423.
  KM3 FAILED as written: the planted family response was returned with chi2 / null = 5.4e-2 (line 1e-6): a map
  without the pT factor cannot reproduce a term proportional to pT.  The read-out of the harmonic was inside its line.
  M1 (0.55) not met (1.38, line 1.3);  M2, M3, M4, M5 met;  M5b (0.15) not met.
Known answers of run 2 (lines written before run 2):
  KM3' the family's own response for c_g1 = +3e-3, given to F3 as data with the real errors and no noise: chi2 below
       5e-3 of the null; the cosine amplitude of O within 5 percent of 3e-3 in the four eta bins beyond |eta| = 1.2 and
       below 1.5e-4 in the four inner bins.  (What is left: D_g is a group average, and pT varies inside a row.)
Predictions for run 2 (written after run 1 was read, before run 2; probability):
  N1 (0.5)  with the pT factor the general map's chi2 / dof is below 1.3.
  N2 (0.6)  the simulation's map strength on top of the general map lowers chi2 by more than 100: structure finer than
            the map's bins (the simulation's map has 48 x 96 bins, this one 8 x 12).
Added after run 2's first reading (the data's own first harmonic inside |eta| 1.2 is c -2.9e-3, s +0.7e-3; the
simulation's map there is c -2.7e-3, s -0.7e-3), written before the two-halves passes were analysed:
  KM4       the two halves add up: rms of (barrel half + endcap half - whole) below 2 percent of the rms of the whole.
  L1 (0.7)  the strength of the map's endcap half (its eta rows beyond |eta| 1.2), fitted with the barrel half and
            nothing else, is between -1.2 and -0.8: the data do not carry it.
  L2 (0.7)  the strength of the barrel half is between -0.35 and +0.15: the data do carry most of it.
usage: python -B map_analyse.py -> map_analysis.json, map_solution.npz
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
NE, NP = 8, 12
NB = NE * NP
NMIN = 100
INNER = np.isin(np.arange(NE), (2, 3, 4, 5))
SCALE = np.concatenate([np.full(NB, 2e-3), np.repeat(np.where(INNER, 2e-3, 8e-3), NP)])
PHI_C = -np.pi + (np.arange(NP) + 0.5) * np.pi / 6.0


def mstat(a):
    with np.errstate(divide="ignore", invalid="ignore"):
        n = a[..., 0]
        mx = a[..., 1] / n
        var = a[..., 2] / n - mx * mx
        return mx, var, n * n / a[..., 5], n


def dstat(a):
    with np.errstate(divide="ignore", invalid="ignore"):
        n = a[..., 0]
        mx = a[..., 1] / n
        return mx, a[..., 2] / n - mx * mx, n


def demean(v, w, g, G):
    sw = np.bincount(g, weights=w, minlength=G)
    if v.ndim == 1:
        return v - (np.bincount(g, weights=w * v, minlength=G) / sw)[g]
    return np.stack([demean(v[:, j], w, g, G) for j in range(v.shape[1])], axis=1)


class Rows:
    def __init__(self):
        zm = np.load(os.path.join(HERE, "map_model_Z.npz"))
        ids = [str(t) for t in zm["ids"]]
        S = {t: zm["sums"][i].reshape(-1, zm["sums"].shape[-1]) for i, t in enumerate(ids)}
        D = np.load(os.path.join(HERE, "map_data_Z.npz"))["sums"].reshape(-1, 7)
        h_a, prior, step4 = float(zm["h_a"]), zm["prior"], zm["step4_c"]
        mB, vB, neff, nB = mstat(S["B"])
        md, vd, nd = dstat(D)
        with np.errstate(divide="ignore", invalid="ignore"):
            fpos, fneg = S["B"][:, 6] / nB / 45.0, S["B"][:, 7] / nB / 45.0
        iep, jp, ien, jn = np.unravel_index(np.arange(D.shape[0]), (NE, NP, NE, NP))
        mean = lambda t: mstat(S[t])[0]
        cols = {"a": (mean("a+") - mean("a-")) / (2 * h_a), "lam": mB - mean("B0"),
                "lam_b": mB - mean("B0b"), "lam_e": mB - mean("B0e")}
        for k in (2, 3, 8, 9):
            cols["f%d" % k] = (mean("f%d+" % k) - mean("f%d-" % k)) / (2 * 0.10 * prior[k])
        for nm in ("c", "s"):
            for g in range(4):
                cols["%s%d" % (nm, g)] = (mean("%s%d+" % (nm, g)) - mean("%s%d-" % (nm, g))) / (2 * step4[g])
        ok = (nd >= NMIN) & (neff >= NMIN) & np.isfinite(md) & np.isfinite(mB)
        for v in cols.values():
            ok &= np.isfinite(v)
        self.n = int(ok.sum())
        self.y = (md - mB)[ok]
        self.e2 = (vd / nd + vB / neff)[ok]
        self.w = 1.0 / self.e2
        self.iep, self.jp, self.ien, self.jn = iep[ok], jp[ok], ien[ok], jn[ok]
        self.nd, self.fpos, self.fneg = nd[ok], fpos[ok], fneg[ok]
        names, self.g = np.unique((self.iep * NE + self.ien) * NP + (self.jn - self.jp) % NP, return_inverse=True)
        self.G = names.size
        self.cols = {k: v[ok] for k, v in cols.items()}
        num = np.bincount(self.g, weights=self.w * self.cols["a"], minlength=self.G)
        self.Dg = (num / np.bincount(self.g, weights=self.w, minlength=self.G))[self.g]
        A = np.zeros((self.n, 2 * NB))
        r = np.arange(self.n)
        bp, bn = self.iep * NP + self.jp, self.ien * NP + self.jn
        np.add.at(A, (r, bp), 0.5 * self.Dg)
        np.add.at(A, (r, bn), 0.5 * self.Dg)
        np.add.at(A, (r, NB + bp), 0.5 * self.Dg * self.fpos)
        np.add.at(A, (r, NB + bn), -0.5 * self.Dg * self.fneg)
        self.Amap = A

    def white(self, A, y=None):
        y = self.y if y is None else y
        sw = np.sqrt(self.w)
        return demean(A, self.w, self.g, self.G) * sw[:, None], demean(y, self.w, self.g, self.G) * sw

    def fit(self, A, y=None):
        Aw, yw = self.white(A, y)
        U, S, Vt = np.linalg.svd(Aw, full_matrices=False)
        r = int((S > S[0] * 1e-9).sum())
        z = U[:, :r].T @ yw
        chi0 = float(yw @ yw)
        return {"chi2": chi0 - float(z @ z), "chi2_null": chi0, "rank": r, "ndf": self.n - self.G - r,
                "x": Vt[:r].T @ (z / S[:r]), "cov": (Vt[:r].T / S[:r] ** 2) @ Vt[:r], "z": z}


def harmonic(x, cov, n=1):
    """Harmonic of order n of the charge-odd part O per eta bin: (cos, sin) amplitudes, covariance, the functional."""
    out = []
    for ie in range(NE):
        L = np.zeros((2, 2 * NB))
        for row, f in ((0, np.cos), (1, np.sin)):
            L[row, NB + ie * NP + np.arange(NP)] = (2.0 / NP) * f(n * PHI_C)
        out.append((L @ x, L @ cov @ L.T, L))
    return out


def main():
    R = Rows()
    out = {"label": "probe, sandbox; numbers not to be quoted", "n_rows": R.n, "n_groups": R.G,
           "n_pairs_in_rows": float(R.nd.sum()), "row_error_MeV_median": float(1e3 * np.median(np.sqrt(R.e2))),
           "largest_abs_residual_MeV": float(1e3 * np.max(np.abs(demean(R.y, R.w, R.g, R.G)))),
           "D_g_GeV": [float(R.Dg.min()), float(np.median(R.Dg)), float(R.Dg.max())],
           "pt_over_45": [float(min(R.fpos.min(), R.fneg.min())), float(np.median(R.fpos)), float(max(R.fpos.max(), R.fneg.max()))]}
    print("rows %d in %d offset groups, %.0f data pairs; median row error %.0f MeV; response to a uniform shift %.1f (median %.1f) GeV; pT/45 %.2f to %.2f"
          % (R.n, R.G, R.nd.sum(), out["row_error_MeV_median"], R.Dg.min(), np.median(R.Dg), out["pt_over_45"][0], out["pt_over_45"][2]))
    fam = np.stack([R.cols["f%d" % k] for k in (2, 3, 8, 9)], axis=1)
    four = np.stack([R.cols["%s%d" % (nm, g)] for nm in ("c", "s") for g in range(4)], axis=1)
    lam = R.cols["lam"][:, None]
    ladder, fits = {}, {}
    for name, A in (("F1 family (c, s of two groups)", fam), ("F2 four |eta| groups", four),
                    ("FL strength of the simulation's map", lam), ("FL1 strength and family", np.concatenate([lam, fam], axis=1)),
                    ("FL2 strength and four groups", np.concatenate([lam, four], axis=1)),
                    ("F3 general per-muon map", R.Amap), ("FL3 general map and strength", np.concatenate([lam, R.Amap], axis=1))):
        f = R.fit(A)
        fits[name] = f
        small = f["rank"] <= 9
        ladder[name] = {"chi2": f["chi2"], "rank": f["rank"], "ndf": f["ndf"], "x": (f["x"].tolist() if small else None),
                        "sigma": (np.sqrt(np.diag(f["cov"])).tolist() if small else None)}
    f3 = fits["F3 general per-muon map"]
    chi0 = f3["chi2_null"]
    out["F0"] = {"chi2": chi0, "ndf": R.n - R.G}
    print("\nladder (chi2 / dof):")
    print("  %-38s %9.1f / %4d = %5.2f" % ("F0 nothing", chi0, R.n - R.G, chi0 / (R.n - R.G)))
    for k, v in ladder.items():
        extra = "" if v["x"] is None else "   " + " ".join("%+.2e" % a for a in v["x"])
        print("  %-38s %9.1f / %4d = %5.2f   takes %8.1f with %3d directions%s" % (k, v["chi2"], v["ndf"], v["chi2"] / v["ndf"], chi0 - v["chi2"], v["rank"], extra))
    out["ladder"] = ladder
    for k in ("FL strength of the simulation's map", "FL1 strength and family", "FL2 strength and four groups"):
        print("  lambda in '%s': %+.3f +- %.3f" % (k, ladder[k]["x"][0], ladder[k]["sigma"][0]))
    fl3 = fits["FL3 general map and strength"]
    # ---- the simulation's map in two halves: its rows inside |eta| 1.2 and beyond, each with its own strength
    lb, le = R.cols["lam_b"], R.cols["lam_e"]
    add = float(np.sqrt(np.mean((lb + le - R.cols["lam"]) ** 2)) / np.sqrt(np.mean(R.cols["lam"] ** 2)))
    two = R.fit(np.stack([lb, le], axis=1))
    two4 = R.fit(np.concatenate([np.stack([lb, le], axis=1), four], axis=1))
    s2, s24 = np.sqrt(np.diag(two["cov"])), np.sqrt(np.diag(two4["cov"]))
    out["two_strengths"] = {"additivity_rms_relative": add, "alone": {"x": two["x"].tolist(), "sigma": s2.tolist(), "chi2": two["chi2"], "ndf": two["ndf"]},
                            "with_four_groups": {"x": two4["x"].tolist(), "sigma": s24.tolist(), "chi2": two4["chi2"], "ndf": two4["ndf"]}}
    print("  the map in two halves (KM4 additivity: rms of (barrel + endcap - whole) / rms of whole = %.1e)" % add)
    print("    alone:            barrel half %+.3f +- %.3f   endcap half %+.3f +- %.3f   chi2 %.1f / %d" % (two["x"][0], s2[0], two["x"][1], s2[1], two["chi2"], two["ndf"]))
    print("    with four groups: barrel half %+.3f +- %.3f   endcap half %+.3f +- %.3f   chi2 %.1f / %d" % (two4["x"][0], s24[0], two4["x"][1], s24[1], two4["chi2"], two4["ndf"]))

    # ---- the map's directions
    z = f3["z"]
    sp = np.linalg.svd(R.white(R.Amap * SCALE[None, :])[0], compute_uv=False)
    sp = sp[sp > sp[0] * 1e-9]
    n_fixed, n_prior = int((sp >= 3.0).sum()), int((sp <= 1.0 / 3.0).sum())
    out["map"] = {"rank": f3["rank"], "unknowns": 2 * NB, "n_directions_above_3_sigma": int((np.abs(z) > 3).sum()),
                  "expected_above_3_sigma_if_nothing": 0.0027 * f3["rank"], "n_above_5_sigma": int((np.abs(z) > 5).sum()),
                  "n_fixed_by_data": n_fixed, "n_partial": int(sp.size - n_fixed - n_prior), "n_back_to_prior": n_prior,
                  "data_error_over_scale_sorted": (1.0 / sp).tolist()}
    print("\nthe map: %d unknowns, rank %d; directions fixed by the data (error at most a third of the scale): %d, partial %d, back to the prior %d"
          % (2 * NB, f3["rank"], n_fixed, sp.size - n_fixed - n_prior, n_prior))
    print("  directions that differ from zero by more than 3 (5) of their errors: %d (%d); expected by chance %.1f"
          % ((np.abs(z) > 3).sum(), (np.abs(z) > 5).sum(), 0.0027 * f3["rank"]))

    # ---- charge-odd harmonics per eta bin
    x, cov = f3["x"], f3["cov"]
    h1, h2 = harmonic(x, cov, 1), harmonic(x, cov, 2)
    print("\ncharge-odd part O per eta bin (the layer's units): first harmonic (cos = c, sin = s) and second-harmonic amplitude")
    hrows = []
    for ie in range(NE):
        (v1, c1, _), (v2, c2, _) = h1[ie], h2[ie]
        e1 = np.sqrt(np.diag(c1))
        hrows.append({"eta_lo": -2.4 + 0.6 * ie, "cos1": float(v1[0]), "sin1": float(v1[1]), "e_cos1": float(e1[0]), "e_sin1": float(e1[1]),
                      "cos2": float(v2[0]), "sin2": float(v2[1]), "amp2": float(np.hypot(*v2)), "e_amp2": float(np.sqrt(np.trace(c2) / 2)),
                      "chi2_h1": float(v1 @ np.linalg.solve(c1, v1)), "chi2_h2": float(v2 @ np.linalg.solve(c2, v2))})
        print("  eta %+.1f to %+.1f   c %+.2e +- %.1e   s %+.2e +- %.1e   (chi2 %6.0f)   second harmonic %.2e +- %.1e (chi2 %6.0f)"
              % (-2.4 + 0.6 * ie, -1.8 + 0.6 * ie, v1[0], e1[0], v1[1], e1[1], hrows[-1]["chi2_h1"], hrows[-1]["amp2"], hrows[-1]["e_amp2"], hrows[-1]["chi2_h2"]))
    out["odd_harmonics"] = hrows
    L = h1[7][2] - h1[0][2]
    dv = L @ x
    m4 = float(dv @ np.linalg.solve(L @ cov @ L.T, dv))
    out["M4_chi2_outer_bins_differ"] = m4
    print("  first harmonic, eta > 1.8 minus eta < -1.8: (%+.2e, %+.2e), chi2 %.1f for 2" % (dv[0], dv[1], m4))
    # the share of O's variance (over bins, phi-mean removed) that one first harmonic per |eta| group leaves, as sim_map_decomp.py
    O = x[NB:].reshape(NE, NP)
    O = O - O.mean(axis=1, keepdims=True)
    left = {}
    for name, rows in (("|eta| < 1.2", np.flatnonzero(INNER)), ("|eta| >= 1.2", np.flatnonzero(~INNER))):
        A1 = np.tile(np.stack([np.cos(PHI_C), np.sin(PHI_C)], axis=1), (rows.size, 1))
        yv = O[rows].reshape(-1)
        co, *_ = np.linalg.lstsq(A1, yv, rcond=None)
        left[name] = {"rms": float(np.sqrt(np.mean(yv ** 2))), "left_after_one_first_harmonic": float(np.mean((yv - A1 @ co) ** 2) / np.mean(yv ** 2))}
    out["O_left_after_layer_form"] = left
    print("  O (phi-mean removed): rms %.2e inside |eta| 1.2, %.2e beyond; share of its variance left after one first harmonic per group: %.3f and %.3f (noise included)"
          % (left["|eta| < 1.2"]["rms"], left["|eta| >= 1.2"]["rms"], left["|eta| < 1.2"]["left_after_one_first_harmonic"], left["|eta| >= 1.2"]["left_after_one_first_harmonic"]))

    # ---- the same ladder against the model WITHOUT the simulation's map: what the data's own map looks like
    y0 = R.y + R.cols["lam"]
    lad0 = {}
    for name, A in (("family", fam), ("four |eta| groups", four), ("general per-muon map", R.Amap)):
        f = R.fit(A, y=y0)
        lad0[name] = {"chi2": f["chi2"], "ndf": f["ndf"], "rank": f["rank"], "x": (f["x"].tolist() if f["rank"] <= 9 else None),
                      "sigma": (np.sqrt(np.diag(f["cov"])).tolist() if f["rank"] <= 9 else None)}
        if name.startswith("general"):
            f30 = f
    chi00 = f30["chi2_null"]
    out["against_model_without_map"] = {"F0": {"chi2": chi00, "ndf": R.n - R.G}, "ladder": lad0}
    print("\nagainst the model WITHOUT the simulation's map (data - model without map):")
    print("  %-24s %9.1f / %4d = %5.2f" % ("nothing", chi00, R.n - R.G, chi00 / (R.n - R.G)))
    for k, v in lad0.items():
        print("  %-24s %9.1f / %4d = %5.2f   takes %8.1f" % (k, v["chi2"], v["ndf"], v["chi2"] / v["ndf"], chi00 - v["chi2"]))
    x0, cov0 = f30["x"], f30["cov"]
    g1, g2 = harmonic(x0, cov0, 1), harmonic(x0, cov0, 2)
    own = []
    print("  the data's own charge-odd part per eta bin: c, s, second-harmonic amplitude")
    for ie in range(NE):
        (v1, c1, _), (v2, c2, _) = g1[ie], g2[ie]
        e1 = np.sqrt(np.diag(c1))
        own.append({"eta_lo": -2.4 + 0.6 * ie, "cos1": float(v1[0]), "sin1": float(v1[1]), "e_cos1": float(e1[0]), "e_sin1": float(e1[1]),
                    "cos2": float(v2[0]), "sin2": float(v2[1]), "amp2": float(np.hypot(*v2)), "e_amp2": float(np.sqrt(np.trace(c2) / 2))})
        print("    eta %+.1f to %+.1f   c %+.2e +- %.1e   s %+.2e +- %.1e   second harmonic %.2e +- %.1e"
              % (-2.4 + 0.6 * ie, -1.8 + 0.6 * ie, v1[0], e1[0], v1[1], e1[1], own[-1]["amp2"], own[-1]["e_amp2"]))
    O0 = x0[NB:].reshape(NE, NP)
    O0 = O0 - O0.mean(axis=1, keepdims=True)
    left0 = {}
    for name, rows in (("|eta| < 1.2", np.flatnonzero(INNER)), ("|eta| >= 1.2", np.flatnonzero(~INNER))):
        A1 = np.tile(np.stack([np.cos(PHI_C), np.sin(PHI_C)], axis=1), (rows.size, 1))
        yv = O0[rows].reshape(-1)
        co, *_ = np.linalg.lstsq(A1, yv, rcond=None)
        # variance of the entries after the phi-mean of each eta bin is removed (the phi-mean itself is not fixed by the rows)
        T = np.eye(NP) - np.full((NP, NP), 1.0 / NP)
        noise = float(np.mean([np.mean(np.diag(T @ cov0[NB + r * NP:NB + (r + 1) * NP, NB + r * NP:NB + (r + 1) * NP] @ T)) for r in rows]))
        left0[name] = {"rms": float(np.sqrt(np.mean(yv ** 2))), "left_after_one_first_harmonic": float(np.mean((yv - A1 @ co) ** 2) / np.mean(yv ** 2)),
                       "noise_share_of_variance": noise / float(np.mean(yv ** 2))}
    out["against_model_without_map"].update({"odd_harmonics": own, "O_left_after_layer_form": left0})
    print("  the data's own O (phi-mean removed): rms %.2e inside |eta| 1.2, %.2e beyond; left after one first harmonic per group: %.3f and %.3f; noise is %.3f and %.3f of the variance"
          % (left0["|eta| < 1.2"]["rms"], left0["|eta| >= 1.2"]["rms"], left0["|eta| < 1.2"]["left_after_one_first_harmonic"],
             left0["|eta| >= 1.2"]["left_after_one_first_harmonic"], left0["|eta| < 1.2"]["noise_share_of_variance"], left0["|eta| >= 1.2"]["noise_share_of_variance"]))

    # ---- KM3' planted family response
    fp = R.fit(R.Amap, y=3e-3 * R.cols["f8"])
    hp = harmonic(fp["x"], fp["cov"], 1)
    cos_p = [float(h[0][0]) for h in hp]
    out["KM3p"] = {"chi2_over_null": fp["chi2"] / fp["chi2_null"], "cos1_per_eta_bin": cos_p, "sin1_per_eta_bin": [float(h[0][1]) for h in hp]}
    print("\nKM3' planted c_g1 = 3e-3: chi2 / null %.1e ; returned cosine amplitude per eta bin: %s" % (out["KM3p"]["chi2_over_null"], " ".join("%+.2e" % v for v in cos_p)))

    f1 = ladder["F1 family (c, s of two groups)"]
    tests = {"KM3'": bool(out["KM3p"]["chi2_over_null"] < 5e-3 and all(abs(cos_p[i] / 3e-3 - 1) < 0.05 for i in (0, 1, 6, 7)) and all(abs(cos_p[i]) < 1.5e-4 for i in (2, 3, 4, 5))),
             "N1": bool(f3["chi2"] / f3["ndf"] < 1.3), "N2": bool(f3["chi2"] - fl3["chi2"] > 100.0),
             "KM4": bool(add < 0.02), "L1": bool(-1.2 < two["x"][1] < -0.8), "L2": bool(-0.35 < two["x"][0] < 0.15),
             "M2 (again)": bool((chi0 - f1["chi2"]) < 0.5 * (chi0 - f3["chi2"])), "M3 (again)": bool(out["map"]["n_directions_above_3_sigma"] > 20),
             "M4 (again)": bool(m4 > 11.8)}
    out["tests"] = tests
    print("\n", tests)
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    sd0 = np.sqrt(np.clip(np.diag(cov0), 0, None))
    np.savez(os.path.join(HERE, "map_solution.npz"), E=x[:NB].reshape(NE, NP), O=x[NB:].reshape(NE, NP), sdE=sd[:NB].reshape(NE, NP),
             sdO=sd[NB:].reshape(NE, NP), cov=cov, O_own=x0[NB:].reshape(NE, NP), E_own=x0[:NB].reshape(NE, NP),
             sdO_own=sd0[NB:].reshape(NE, NP))
    with open(os.path.join(HERE, "map_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
