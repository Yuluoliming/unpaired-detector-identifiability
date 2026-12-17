# -*- coding: utf-8 -*-
"""The stretch function: the report after the last pass (probe; CPU).

Label: probe; my check (Fable), no second implementation.  Sandbox numbers, not results.
The final point is the base of the last finite-difference pass N: its spectra are exact, and its Jacobian gives the
posterior at that point.  The side tracks are read at the points evaluated exactly in that pass.
Writes sf_result.json (tables, chi2, tiers, known answers, predictions), sf_heldout_points.json (the points whose
tables go onto the held-out resonances) and sf_figure_data.npz.
usage: python -B sf_report.py N
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import sf_fit as F  # noqa: E402
import sf_par as P  # noqa: E402

J = F.J
KN = ["core z 0-1", "shoulder z 1-2", "z 2-3.5 up", "z 2-3.5 down", "z >= 3.5 up", "z >= 3.5 down"]


def exact(cells, npz, point, vf_point="base", mode="fit"):
    out = {}
    for cl in cells:
        f = F.share_of(npz, point, cl)
        vf = F.vf_of(npz, vf_point, cl)
        p, pull, s2, mu = F.cell_fit(cl, f, vf if mode == "fit" else None, mode)
        k = p[1] + p[2] * cl["x"]
        out[cl["name"]] = {"chi2": float(pull @ pull), "p": p, "sig": cl["d"] - k * cl["ss"], "mod": p[0] * f, "var": s2, "cen": cl["cen"][cl["use"]],
                           "var_data": cl["d"] + k * k * cl["ss"], "var_model": p[0] ** 2 * vf}
    return out


def sums(ex):
    return (float(sum(v["chi2"] for k, v in ex.items() if k[0] == "Z")), float(sum(v["chi2"] for k, v in ex.items() if k[0] == "J")))


def wing(ex):
    """Cells 4 + 9: data signal minus model signal at 97-101 GeV, with the error from data and from the model."""
    d = e2 = m = 0.0
    for c in ("Z4", "Z9"):
        r = ex[c]
        sel = (r["cen"] > 97) & (r["cen"] < 101)
        d += float((r["sig"] - r["mod"])[sel].sum())
        m += float(r["mod"][sel].sum())
        e2 += float((r["var_data"] + r["var_model"])[sel].sum())
    return {"pairs": d, "error": float(np.sqrt(e2)), "relative": d / m, "relative_error": float(np.sqrt(e2)) / m}


def wing_unseen(cells_m, npz, point):
    """Cells 4 + 9 at 97-101 GeV with N, k0, k1 fitted WITHOUT those bins and the model extrapolated into them."""
    d = e2 = m = 0.0
    for cl in cells_m:
        if cl["name"] not in ("Z4", "Z9"):
            continue
        p, pull, s2, mu = F.cell_fit(cl, F.share_of(npz, point, cl), F.vf_of(npz, "base", cl), "fit")
        h = F.hist_of(npz, point, cl)
        w2 = npz["Z_w2"][list(npz["Z_cells"]).index(cl["cell"])]
        sc = p[0] / h[cl["use"]].sum()
        sel = (cl["cen"] > 97) & (cl["cen"] < 101)
        k = p[1] + p[2] * cl["x_all"]
        d += float((cl["d_all"] - k * cl["ss_all"] - sc * h)[sel].sum())
        m += float((sc * h)[sel].sum())
        e2 += float((cl["d_all"] + k * k * cl["ss_all"] + sc * sc * w2)[sel].sum())
    return {"pairs": d, "error": float(np.sqrt(e2)), "relative": d / m, "relative_error": float(np.sqrt(e2)) / m}


def main():
    n = int(sys.argv[1])
    npz = np.load(os.path.join(HERE, "sf_out_jac%d.npz" % n))
    npz1 = np.load(os.path.join(HERE, "sf_out_jac1.npz"))
    spec = J(os.path.join(HERE, "sf_in_jac%d.json" % n))
    st = J(os.path.join(HERE, "sf_state%d.json" % n))
    stp = J(os.path.join(HERE, "sf_state%d.json" % (n - 1)))
    lam, th = np.array(spec["points"]["base"]["lam"]), np.array(spec["points"]["base"]["theta"])
    lamB, thB = np.array(J(os.path.join(HERE, "sf_in_jac1.json"))["points"]["base"]["lam"]), np.array(J(os.path.join(HERE, "sf_in_jac1.json"))["points"]["base"]["theta"])
    cells, cells_m = F.load_cells(), F.load_cells(mask_wing=True)
    lm = F.build_lm(cells, npz)
    s_lam = st["s_lam"]
    res = {"label": "probe; the stretch function fitted to the J/psi and Z spectra", "last_pass": n, "s_lam": s_lam, "knots": list(P.KNOTS), "nodes": list(P.NODES)}

    # ---- the posterior at the final point (no step taken, no trust term)
    sol = F.solve_lin(cells, lm, lam, th, s_lam, trust=False)
    C = sol["cov"]
    sd = np.sqrt(np.diag(C))
    ng = P.NPT * P.NK
    A = np.zeros((P.NLAM, P.NLAM))
    for g in range(P.NG):
        A[g * ng:(g + 1) * ng, g * ng:(g + 1) * ng] = np.eye(ng) - 1.0 / ng
    Ce = A @ C[:P.NLAM, :P.NLAM] @ A.T
    dev, sd_dev = A @ lam, np.sqrt(np.diag(Ce))
    prior_dev = s_lam * np.sqrt(1.0 - 1.0 / ng)
    level = [float(lam[g * ng:(g + 1) * ng].mean()) for g in range(P.NG)]
    sd_level = [float(np.sqrt(np.ones(ng) @ C[g * ng:(g + 1) * ng, g * ng:(g + 1) * ng] @ np.ones(ng)) / ng) for g in range(P.NG)]
    prior_level = float(np.sqrt(F.KAPPA_PRIOR ** 2 + s_lam ** 2 / ng))
    ratio = sd_dev / prior_dev
    tier = np.where(ratio <= 0.316, "data", np.where(ratio >= 0.949, "prior", "partial"))
    prior_slope = float(np.sqrt(F.KAPPA_PRIOR ** 2 + s_lam ** 2))            # the ln slope's own total prior (level + deviation)
    ratio_slope = sd[:P.NLAM] / prior_slope
    tier_slope = np.where(ratio_slope <= 0.316, "data", np.where(ratio_slope >= 0.949, "prior", "partial"))
    res["tiers_by_the_slopes_own_prior"] = {"prior_sd_ln_slope": prior_slope, "ratio": ratio_slope.tolist(), "tier": tier_slope.tolist(),
                                             "count": {t: int((tier_slope == t).sum()) for t in ("data", "partial", "prior")}}
    res["final"] = {"lam": lam.tolist(), "theta": th.tolist(), "slope": np.exp(lam).tolist(), "sd_ln_slope": sd[:P.NLAM].tolist(),
                    "deviation_from_group_level": dev.tolist(), "sd_deviation": sd_dev.tolist(), "prior_sd_deviation": float(prior_dev),
                    "ratio_posterior_over_prior": ratio.tolist(), "tier": tier.tolist(), "names": P.lam_names(),
                    "group_level_ln": level, "sd_group_level": sd_level, "prior_sd_group_level": prior_level,
                    "shifts": dict(zip(P.SHIFT_NAMES, th[list(P.SHIFT_IDX)].tolist())), "sd_shifts": dict(zip(P.SHIFT_NAMES, sd[P.NLAM:].tolist())),
                    "remaining_step_in_posterior_errors": float(np.max(np.abs(sol["delta"]) / sd)), "remaining_step_ln_slope": float(np.max(np.abs(sol["delta"][:P.NLAM]))),
                    "linearised_chi2_after_that_step": sol["chi2_data"]}
    print("final point = base of pass %d; s_lam %g; remaining step %.3f in ln slope = %.2f posterior errors" % (n, s_lam, res["final"]["remaining_step_ln_slope"],
          res["final"]["remaining_step_in_posterior_errors"]))
    print("group levels (ln slope): %s ± %s (prior ± %.3f) -> slope %s" % (np.round(level, 4), np.round(sd_level, 4), prior_level, np.round(np.exp(level), 4)))
    T = np.exp(lam).reshape(P.NG, P.NPT, P.NK)
    E = (np.exp(lam) * sd[:P.NLAM]).reshape(P.NG, P.NPT, P.NK)
    R = ratio.reshape(P.NG, P.NPT, P.NK)
    for g in range(P.NG):
        print(" |eta| %s 1.2      pT node  " % ("<" if g == 0 else ">=") + "            ".join("%g" % v for v in P.NODES))
        for k in range(P.NK):
            print("   %-15s " % KN[k] + "  ".join("%.3f±%.3f (%.2f)" % (T[g, i, k], E[g, i, k], R[g, i, k]) for i in range(P.NPT)))
    # ---- how well the point is defined: the exact objective (chi2 + priors, prior width of the final fit) at every
    # base, and the spread of the last three bases in units of the posterior errors
    Lp = F.prior_rows(s_lam)[0]
    conv = {}
    for i in range(1, n + 1):
        b = J(os.path.join(HERE, "sf_in_jac%d.json" % i))["points"]["base"]
        c2 = sum(v["chi2"] for v in J(os.path.join(HERE, "sf_state%d.json" % i))["exact_at_base"].values())
        pl = float(np.sum((Lp @ np.array(b["lam"])) ** 2))
        ps = float(np.sum((np.array(b["theta"])[list(P.SHIFT_IDX)] / np.array(P.SHIFT_PRIOR)) ** 2))
        dist = np.concatenate([np.array(b["lam"]) - lam, (np.array(b["theta"]) - th)[list(P.SHIFT_IDX)]])
        conv[str(i)] = {"exact_chi2": float(c2), "prior": pl + ps, "objective": float(c2) + pl + ps, "largest_distance_to_final_in_posterior_errors": float(np.max(np.abs(dist) / sd)),
                        "mahalanobis_distance_to_final": float(np.sqrt(dist @ np.linalg.solve(C, dist)))}
        print("   base of pass %d: exact chi2 %.1f + prior %.1f = %.1f; distance to the final point: largest %.2f posterior errors, Mahalanobis %.2f"
              % (i, c2, pl + ps, c2 + pl + ps, conv[str(i)]["largest_distance_to_final_in_posterior_errors"], conv[str(i)]["mahalanobis_distance_to_final"]))
    res["convergence"] = conv
    best = min(conv, key=lambda k: conv[k]["objective"])
    res["convergence_lowest_exact_objective_at_pass"] = int(best)
    cnt ={t: int((tier == t).sum()) for t in ("data", "partial", "prior")}
    res["final"]["tiers_count"] = cnt
    print(" tiers of the 48 deviations (posterior / prior of the deviation from the group's level; lines 0.316, 0.949): %s" % cnt)
    print(" tiers of the 48 ln slopes against their own total prior %.4f: %s" % (prior_slope, res["tiers_by_the_slopes_own_prior"]["count"]))
    for k in range(P.NK):
        print("   %-15s deviation ratio %s   own-prior ratio %s" % (KN[k], np.round(R[:, :, k].ravel(), 2), np.round(ratio_slope.reshape(P.NG, P.NPT, P.NK)[:, :, k].ravel(), 2)))

    # ---- chi2 of the exact spectra, fit variance and the diagnostics' variance
    ex = {"B' (uniform, kappa of the twelve-parameter fit)": exact(cells, npz1, "base"), "stretch function": exact(cells, npz, "base")}
    for t, name in (("uni", "best uniform on this statistic"), ("half", "prior width halved"), ("double", "prior width doubled"), ("wide", "prior width 0.5"),
                    ("mlp", "MLP-generated table")):
        if t in spec["points"]:
            ex[name] = exact(cells, npz, t)
    res["chi2"] = {}
    for name, e in ex.items():
        z, j = sums(e)
        res["chi2"][name] = {"Z": z, "J": j, "sum": z + j, "cells": {k: v["chi2"] for k, v in e.items()}, "wing_97_101_cells_4_9": wing(e)}
        print("%-48s Z %.1f  J/psi %.1f  sum %.1f   97-101 GeV, cells 4+9: %+.0f ± %.0f pairs (%+.2f ± %.2f %%)"
              % (name, z, j, z + j, res["chi2"][name]["wing_97_101_cells_4_9"]["pairs"], res["chi2"][name]["wing_97_101_cells_4_9"]["error"],
                 100 * res["chi2"][name]["wing_97_101_cells_4_9"]["relative"], 100 * res["chi2"][name]["wing_97_101_cells_4_9"]["relative_error"]))
    dg = {"B'": sums(exact(cells, npz1, "base", mode="diag")), "stretch function": sums(exact(cells, npz, "base", mode="diag"))}
    res["chi2_with_the_diagnostics_variance"] = {k: {"Z": v[0], "J": v[1]} for k, v in dg.items()}
    print("with the diagnostics' variance (data only): " + "   ".join("%s: Z %.1f J %.1f" % (k, v[0], v[1]) for k, v in dg.items()))
    res["bins"] = {"Z": 300, "J": 640, "nuisances": 39, "unknowns": F.NP}
    # the masked fit: compare on the masked bins
    if "mask" in spec["points"]:
        em, eb = exact(cells_m, npz, "mask"), exact(cells_m, npz, "base")
        tm = st["tracks"]["mask"]
        lm_ = np.array(spec["points"]["mask"]["lam"])
        res["mask"] = {"chi2_masked_bins_at_masked_fit": sum(sums(em)), "chi2_masked_bins_at_main_fit": sum(sums(eb)),
                       "largest_difference_ln_slope": float(np.max(np.abs(lm_ - lam))), "largest_difference_in_main_posterior_errors": float(np.max(np.abs(lm_ - lam) / sd[:P.NLAM])),
                       "lam": lm_.tolist(), "wing_at_masked_fit": wing(exact(cells, npz, "mask")),
                       "wing_unseen": {"B' (uniform)": wing_unseen(cells_m, npz1, "base"), "stretch function (all bins fitted)": wing_unseen(cells_m, npz, "base"),
                                       "stretch function fitted without those bins": wing_unseen(cells_m, npz, "mask")}}
        print("fit without the Z's 97-101 GeV bins: chi2 on the remaining bins %.1f (main fit there %.1f); largest change of a ln slope %.3f = %.2f posterior errors; "
              "97-101 excess with that model %+.0f ± %.0f pairs" % (res["mask"]["chi2_masked_bins_at_masked_fit"], res["mask"]["chi2_masked_bins_at_main_fit"],
              res["mask"]["largest_difference_ln_slope"], res["mask"]["largest_difference_in_main_posterior_errors"],
              res["mask"]["wing_at_masked_fit"]["pairs"], res["mask"]["wing_at_masked_fit"]["error"]))
        for k, v in res["mask"]["wing_unseen"].items():
            print("   97-101 GeV, cells 4 + 9, nuisances fitted without those bins: %-44s %+.0f ± %.0f pairs (%+.2f ± %.2f %%)"
                  % (k, v["pairs"], v["error"], 100 * v["relative"], 100 * v["relative_error"]))
    res["loco"] = {k: v["sum"] for k, v in st["loco"].items()}
    res["loco_by_pass"] = {str(i): {k: v["sum"] for k, v in J(os.path.join(HERE, "sf_state%d.json" % i))["loco"].items()} for i in range(1, n + 1)}
    if "mlp" in st["tracks"]:
        hh = [h for i in range(2, n + 1) for h in J(os.path.join(HERE, "sf_state%d.json" % i))["tracks"].get("mlp", {}).get("history", [])[-1:] if "heldout_by_alpha" in h]
        res["mlp"] = {"alpha": st["tracks"]["mlp"]["alpha"], "heldout_by_alpha": hh[-1]["heldout_by_alpha"] if hh else None, "heldout_from_pass": hh[-1]["pass"] if hh else None,
                      "lam": spec["points"]["mlp"]["lam"]}
    res["closure"] = {"pass_by_pass": {str(i): J(os.path.join(HERE, "sf_state%d.json" % i)).get("closure_of_previous_step") for i in range(2, n + 1)}}
    res["KL"] = J(os.path.join(HERE, "sf_state1.json"))["KL"]

    # ---- pT dependence of the core and shoulder slopes
    def diff(i, j):
        v = lam[i] - lam[j]
        e = float(np.sqrt(C[i, i] + C[j, j] - 2 * C[i, j]))
        return [float(v), e, float(v / e)]
    ix = lambda g, nn, k: (g * P.NPT + nn) * P.NK + k
    res["pt_dependence"] = {"g%d %s: node %g minus node %g" % (g, KN[k], P.NODES[b], P.NODES[a]): diff(ix(g, b, k), ix(g, a, k))
                            for g in range(P.NG) for k in (0, 1) for a, b in ((0, 1), (0, 2), (1, 2), (2, 3))}
    res["core_vs_shoulder"] = {"g%d node %g: shoulder minus core" % (g, P.NODES[nn]): diff(ix(g, nn, 1), ix(g, nn, 0)) for g in range(P.NG) for nn in range(P.NPT)}
    res["up_vs_down"] = {"g%d node %g %s" % (g, P.NODES[nn], w): diff(ix(g, nn, k), ix(g, nn, k + 1)) for g in range(P.NG) for nn in range(P.NPT) for k, w in ((2, "z 2-3.5: up minus down"), (4, "z >= 3.5: up minus down"))}
    for key in ("pt_dependence", "core_vs_shoulder"):
        print(key + ": " + "   ".join("%s %+.3f±%.3f (%.1f)" % (k, v[0], v[1], v[2]) for k, v in res[key].items() if abs(v[2]) > 1.5))

    # ---- the closed world
    # KC1 as written: one linearised fit from the uniform start, then TWO updates on exact spectra = the closed-world
    # point evaluated in pass 4 (sf_in_jac4.json).  The later points are reported next to it.
    truth = np.array(st["cw_truth"])
    wsol = F.solve_lin(cells, lm, lam, th, 0.5, trust=False)
    sd05 = np.sqrt(np.diag(wsol["cov"]))
    hist = {h["pass"]: h for h in st["tracks"]["cw"]["history"]}
    kc = {}
    for i in range(2, n + 1):
        pt = J(os.path.join(HERE, "sf_in_jac%d.json" % i))["points"]["cw"]
        e_lam = np.array(pt["lam"]) - truth
        e_sh = (np.array(pt["theta"]) - thB)[list(P.SHIFT_IDX)]
        rel = np.abs(np.concatenate([e_lam, e_sh])) / sd05
        rl = rel[:P.NLAM].reshape(P.NG, P.NPT, P.NK)
        kc[str(i - 2)] = {"largest_over_posterior_error": float(rel.max()), "unknowns_outside_0.2": int((rel >= 0.2).sum()),
                          "by_type_largest": {KN[k]: float(rl[:, :, k].max()) for k in range(P.NK)}, "shifts_largest": float(rel[P.NLAM:].max()),
                          "rms_error_ln_slope_by_type": {KN[k]: float(np.sqrt((e_lam.reshape(P.NG, P.NPT, P.NK)[:, :, k] ** 2).mean())) for k in range(P.NK)},
                          "largest_abs_error_ln_slope": float(np.abs(e_lam).max()), "exact_chi2_at_the_point": hist.get(i, {}).get("exact_chi2_at_point")}
    res["KC1"] = {"by_number_of_updates_on_exact_spectra": kc, "judged_at_updates": 2, "pass": bool(kc["2"]["largest_over_posterior_error"] < 0.2),
                  "posterior_error_of_the_s_lam_0.5_fit": {"ln_slope_by_type_mean": {KN[k]: float(sd05[:P.NLAM].reshape(P.NG, P.NPT, P.NK)[:, :, k].mean()) for k in range(P.NK)}}}
    for u, v in kc.items():
        print("KC1 closed world, no noise, %s updates: largest |estimate - truth| / posterior error (s_lam 0.5) %.2f, %d of 52 outside 0.2; by type %s; shifts %.2f; rms error by type %s"
              % (u, v["largest_over_posterior_error"], v["unknowns_outside_0.2"], {k: round(x, 2) for k, x in v["by_type_largest"].items()}, v["shifts_largest"],
                 {k: round(x, 3) for k, x in v["rms_error_ln_slope_by_type"].items()}))
    print("KC1 as written (two updates): %s" % ("pass" if res["KC1"]["pass"] else "FAIL"))
    # ---- the wide prior (s_lam 0.5): what the table does when it is left free (errors: the s_lam 0.5 posterior
    # linearised at the main fit's point, an approximation)
    if "wide" in spec["points"]:
        lw, Cw = np.array(spec["points"]["wide"]["lam"]), wsol["cov"]

        def dw(i, j):
            v, e = lw[i] - lw[j], float(np.sqrt(Cw[i, i] + Cw[j, j] - 2 * Cw[i, j]))
            return [float(v), e, float(v / e)]
        res["wide_prior"] = {"slope": np.exp(lw).tolist(), "sd_ln_slope": sd05[:P.NLAM].tolist(),
                             "up_minus_down": {"g%d node %g %s" % (g, P.NODES[nn], w): dw(ix(g, nn, k), ix(g, nn, k + 1))
                                               for g in range(P.NG) for nn in range(P.NPT) for k, w in ((2, "z 2-3.5"), (4, "z >= 3.5"))}}
        print("wide prior (0.5), up minus down beyond 1.5 errors: " + "   ".join("%s %+.3f±%.3f (%.1f)" % (k, v[0], v[1], v[2])
              for k, v in res["wide_prior"]["up_minus_down"].items() if abs(v[2]) > 1.5))
        Tw = np.exp(lw).reshape(P.NG, P.NPT, P.NK)
        for g in range(P.NG):
            for k in range(P.NK):
                print("   wide g%d %-15s " % (g, KN[k]) + "  ".join("%.3f" % Tw[g, i, k] for i in range(P.NPT)))
    # KC2: noise replicas on the first linearisation
    lm1 = F.build_lm(cells, npz1)
    st1 = J(os.path.join(HERE, "sf_state1.json"))
    nuis = [[st1["exact_at_base"][cl["name"]][k] for k in ("N", "k0", "k1")] for cl in cells]
    dstar = np.concatenate([truth - lamB, np.zeros(4)])
    rng = np.random.default_rng(20261205)

    def world(noise):
        out = []
        for cl, p, f0, Jf, vf in zip(cells, nuis, lm1["f0"], lm1["Jf"], lm1["vf"]):
            f = f0 + Jf @ dstar
            k = p[1] + p[2] * cl["x"]
            mu = p[0] * f + k * cl["ss"]
            if noise:
                mu = mu + rng.standard_normal(mu.size) * np.sqrt(np.maximum(mu, 1.0) + k * k * cl["ss"] + p[0] ** 2 * vf)
            c2 = dict(cl)
            c2["d"] = mu
            out.append(c2)
        return out
    s0 = F.solve_lin(world(False), lm1, lamB, thB, s_lam, trust=False)
    spread = np.sqrt(np.diag(s0["spread"]))
    pulls = np.array([(F.solve_lin(world(True), lm1, lamB, thB, s_lam, trust=False)["delta"] - s0["delta"]) / spread for _ in range(100)])
    mean, width = pulls.mean(axis=0), pulls.std(axis=0, ddof=1)
    res["KC2"] = {"replicas": 100, "s_lam": s_lam, "mean_outside_0.25": int((np.abs(mean) > 0.25).sum()), "width_outside_0.82_1.18": int(((width < 0.82) | (width > 1.18)).sum()),
                  "mean_range": [float(mean.min()), float(mean.max())], "width_range": [float(width.min()), float(width.max())], "median_width": float(np.median(width)),
                  "pass": bool((np.abs(mean) > 0.25).sum() <= 3 and ((width < 0.82) | (width > 1.18)).sum() <= 3)}
    print("KC2 " + json.dumps(res["KC2"]))

    # ---- predictions
    c = res["chi2"]
    b0, fin = c["B' (uniform, kappa of the twelve-parameter fit)"], c["stretch function"]
    pd, cs = res["pt_dependence"], res["core_vs_shoulder"]
    P_ = {}
    P_["PS1"] = {"drop_J": b0["J"] - fin["J"], "hit": bool(b0["J"] - fin["J"] > 150)}
    v = cs["g0 node 10: shoulder minus core"]
    P_["PS2"] = {"shoulder_minus_core": v, "hit": bool(v[0] > 0.05 and v[2] > 2)}
    v = pd["g0 %s: node 40 minus node 10" % KN[0]]
    P_["PS3a"] = {"node40_minus_node10": v, "hit": bool(v[2] > 2)}
    v = pd["g1 %s: node 40 minus node 10" % KN[0]]
    P_["PS3b"] = {"node40_minus_node10": v, "hit": bool(v[2] > 2)}
    ud = [res["up_vs_down"]["g0 node %g z >= 3.5: up minus down" % nd] for nd in (40.0, 70.0)]
    if "mask" in res:
        lmk = np.array(res["mask"]["lam"])
        udm = [float(lmk[ix(0, nn, 4)] - lmk[ix(0, nn, 5)]) / ud[i][1] for i, nn in enumerate((2, 3))]
        P_["PS4"] = {"all_bins_up_minus_down_in_errors": [u[2] for u in ud], "masked_in_the_same_errors": udm, "hit": bool(max(u[2] for u in ud) > 2 and max(udm) < 2)}
    P_["PS5"] = {"drop_Z": b0["Z"] - fin["Z"], "wing_pairs": fin["wing_97_101_cells_4_9"]["pairs"], "hit": bool(b0["Z"] - fin["Z"] < 40 and fin["wing_97_101_cells_4_9"]["pairs"] > 1500)}
    lo = res["loco"]
    P_["PS6"] = {"chosen": st["s_lam_by_loco"], "heldout_chosen": lo["%g" % st["s_lam_by_loco"]], "heldout_0.03": lo["0.03"], "heldout_2": lo["2"],
                 "hit": bool(st["s_lam_by_loco"] in (0.25, 0.5) and lo["0.03"] - lo["%g" % st["s_lam_by_loco"]] > 50 and lo["2"] > lo["%g" % st["s_lam_by_loco"]])}
    inner = [tier[ix(g, nn, k)] == "data" for g in range(P.NG) for nn in range(3) for k in (0, 1)]
    far = [tier[ix(g, nn, k)] == "data" for g in range(P.NG) for nn in range(P.NPT) for k in (4, 5)]
    inner_s = [tier_slope[ix(g, nn, k)] == "data" for g in range(P.NG) for nn in range(3) for k in (0, 1)]
    far_s = [tier_slope[ix(g, nn, k)] == "data" for g in range(P.NG) for nn in range(P.NPT) for k in (4, 5)]
    P_["PS7"] = {"reading_as_written_(ln_slope_against_its_own_prior)": {"core_and_shoulder_nodes_10_20_40_data_determined": int(sum(inner_s)),
                                                                          "far_tail_data_determined": int(sum(far_s)), "hit": bool(sum(inner_s) >= 10 and sum(far_s) < 8)},
                 "stricter_reading_(deviation_against_the_deviations_prior)": {"core_and_shoulder_nodes_10_20_40_data_determined": int(sum(inner)),
                                                                               "far_tail_data_determined": int(sum(far)), "hit": bool(sum(inner) >= 10 and sum(far) < 8)},
                 "hit": bool(sum(inner_s) >= 10 and sum(far_s) < 8)}
    if "mlp" in res and res["mlp"]["heldout_by_alpha"]:
        hb = min(res["mlp"]["heldout_by_alpha"].values())
        tb = min(res["loco_by_pass"][str(res["mlp"]["heldout_from_pass"])][k] for k in res["loco_by_pass"][str(res["mlp"]["heldout_from_pass"])] if float(k) >= 0.03)
        lml = np.array(res["mlp"]["lam"])
        dd = [abs(lml[i] - lam[i]) / sd[i] for i in range(P.NLAM) if tier_slope[i] == "data"]            # the reading as written (own prior)
        dd2 = [abs(lml[i] - lam[i]) / sd[i] for i in range(P.NLAM) if tier[i] == "data"]                 # the stricter reading (deviation)
        far_ = [float(np.exp(lml[ix(g, nn, k)])) for g in range(P.NG) for nn in range(P.NPT) for k in (4, 5)]
        P_["PS8"] = {"heldout_mlp": hb, "heldout_table_same_pass": tb, "data_determined": len(dd), "within_2_errors": int(sum(x < 2 for x in dd)),
                     "stricter_reading": {"data_determined": len(dd2), "within_2_errors": int(sum(x < 2 for x in dd2))},
                     "largest_difference_in_table_errors_among_data_determined": float(max(dd)) if dd else None,
                     "mlp_far_tail_slopes_range": [min(far_), max(far_)],
                     "hit": bool(abs(hb - tb) <= 10 and len(dd) > 0 and sum(x < 2 for x in dd) >= 0.8 * len(dd))}
    cl_ = res["closure"]["pass_by_pass"][str(n)]
    P_["PS9"] = {"exact_minus_predicted": cl_["exact"] - cl_["predicted"], "hit": bool(abs(cl_["exact"] - cl_["predicted"]) <= 5)}
    i20, i10 = ix(0, 1, 0), ix(0, 0, 0)
    dsl = float(np.exp(lam[i20]) - np.exp(lam[i10]))
    P_["PS10"] = {"core_slope_node20_minus_node10": dsl, "hit": bool(0.0 <= dsl <= 0.06)}
    res["predictions"] = P_
    for k, v in P_.items():
        print(k, json.dumps(v, default=float))

    json.dump(res, open(os.path.join(HERE, "sf_result.json"), "w", encoding="utf-8"), indent=1, default=float)
    pts = {"T": {"lam": lamB.tolist(), "theta": thB.tolist()}, "S": {"lam": lam.tolist(), "theta": th.tolist()}}
    if int(best) != n:                                                 # the evaluated base with the lowest exact objective, as a sensitivity
        pts["S%s" % best] = J(os.path.join(HERE, "sf_in_jac%s.json" % best))["points"]["base"]
    for t, name in (("uni", "U"), ("wide", "W"), ("mlp", "M")):
        if t in spec["points"]:
            pts[name] = spec["points"][t]
    json.dump(pts, open(os.path.join(HERE, "sf_heldout_points.json"), "w", encoding="utf-8"), indent=1)
    # ---- figure data: data signal over model signal per bin, inner J/psi cells and Z cells 4 + 9, three models
    keep = {"lam": lam, "sd": sd[:P.NLAM], "lamB": lamB, "ratio": ratio, "sd05": sd05[:P.NLAM], "truth": truth,
            "cw": np.array(spec["points"]["cw"]["lam"]), "cw2": np.array(J(os.path.join(HERE, "sf_in_jac4.json"))["points"]["cw"]["lam"])}
    if "uni" in spec["points"]:
        keep["lamU"] = np.array(spec["points"]["uni"]["lam"])
    if "mlp" in spec["points"]:
        keep["lamM"] = np.array(spec["points"]["mlp"]["lam"])
    if "wide" in spec["points"]:
        keep["lamW"] = np.array(spec["points"]["wide"]["lam"])
        keep["sdW"] = np.array(st["tracks"]["wide"]["sd"])[:P.NLAM] if "sd" in st["tracks"]["wide"] else np.zeros(P.NLAM)
    for tag, name in (("B", "B' (uniform, kappa of the twelve-parameter fit)"), ("U", "best uniform on this statistic"), ("S", "stretch function")):
        if name not in ex:
            continue
        for grp, cl_names in (("Jin", ("J2", "J3", "J7", "J8")), ("Jout", ("J12", "J13", "J17", "J18")), ("Z49", ("Z4", "Z9")), ("Z813", ("Z8", "Z13")), ("Z14", ("Z14",))):
            sg = sum(ex[name][c]["sig"] for c in cl_names)
            md = sum(ex[name][c]["mod"] for c in cl_names)
            vr = sum(ex[name][c]["var"] for c in cl_names)
            keep["%s_%s_ratio" % (tag, grp)], keep["%s_%s_err" % (tag, grp)] = sg / md, np.sqrt(vr) / md
            keep["%s_cen" % grp] = ex[name][cl_names[0]]["cen"]
    np.savez(os.path.join(HERE, "sf_figure_data.npz"), **keep)
    print("written sf_result.json, sf_heldout_points.json, sf_figure_data.npz")


if __name__ == "__main__":
    main()
