# -*- coding: utf-8 -*-
"""The data's ten points predicted from the full simulation, with nothing fitted.  (probe; CPU; data read, no fit)

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.

fd_measure.py read, muon by muon in the full simulation, how far the stored direction follows the curvature error:
a lever arm r_p(pT, |eta|), the relative momentum resolution and the part of the direction error that is independent
of the curvature.  dc_width.py (2026-12-03) measured on data, for the J/psi, the ratio R of the core widths of the two
charge orderings at ten points and fitted ONE effective lever arm to them: 12.14 +- 0.22 cm, chi2 23.2 / 9.
Here the simulation's maps are put on the data's own pairs and the same statistic is read: no free parameter.

Toy (the data's own kinematics as the truth, as in dc_width.toy, but muon by muon from the maps):
    pT_i' = pT_i (1 + e_i),                 e_i ~ N(0, sigma_rel(pT_i, |eta_i|))
    phi_i' = phi_i + q_i KB r_p(pT_i, |eta_i|) (1 / pT_i' - 1 / pT_i) + n_i,      n_i ~ N(0, sigma_ind(pT_i, |eta_i|))
    m' = m0 x mass(pT', eta, phi') / mass(pT, eta, phi)
Maps: eight |eta| classes, linear interpolation in ln pT between the bins' mean pT, held constant outside.
Pairs: dc_width.pairs (J/psi, both |eta| < 1.2, softer muon >= 8, harder >= 13 GeV, with a decay point, phi moved to
it), those within m0 +- 0.10 GeV.  Statistic: dc_width.measure, unchanged.  Four replicas with different seeds; the
toy's error per point is the jackknife error of one replica divided by 2.
What the toy does not contain: background under the peak, the J/psi's radiative tail, non-Gaussian response tails,
any difference between the simulation's and the data's resolution (a variant scales the resolution by 1.10).

Known answers (written before any run; a failure stops the script before the data's points are compared):
  KP1  constant maps r_p = 7 cm, sigma_rel = 0.012, no independent noise: the one-parameter form returns 7 cm within
       2 of its errors and within 10% (the same known answer as dc_width's KW1, through this script's code).
  KP2  the same with r_p = 0: |r_p| below 2 of its errors and below 0.7 cm.
Predictions (written 2026-12-04 after fd_measure.py was read and before this script was run):
  PP1 (0.60)  the effective lever arm read off the toy's ten points lies within 1.5 cm of the data's 12.14 cm.
  PP2 (0.50)  chi2 between the data's ten points and the toy's (errors added in quadrature, nothing fitted) below 40.
  PP3 (0.60)  without the independent direction noise the toy's effective lever arm is higher by 0.3 to 2 cm.
  PP4 (0.35)  outermost |eta| 0.6-1.2, five points: chi2 against the toy below 12 (the one-parameter form had 19.3).
  PP5 (0.70)  scaling the resolution by 1.10 moves the toy's effective lever arm by less than 0.5 cm.
usage: python -B fd_predict.py -> fd_predict.json, log_predict.txt      (FD_SMOKE=1: one replica, every fourth pair)
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DC = os.path.join(os.path.dirname(HERE), "2026-12-03_displaced_charmonium")
sys.path.insert(0, DC)
from dc_common import mass  # noqa: E402
import dc_origin as O  # noqa: E402
import dc_width as W  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
SMOKE = os.environ.get("FD_SMOKE", "") == "1"
TAG = "_smoke" if SMOKE else ""
SEED = 880411 if SMOKE else 20261811
NREP = 1 if SMOKE else 4
KB = O.KB
M0 = W.M0_J
wrap = W.wrap


def lookup(maps, key, pt, aeta):
    """Map value per muon: |eta| class, linear in ln pT between the bins' mean pT, constant outside."""
    ne = maps["eta_edges"].size - 1
    ie = np.clip(np.searchsorted(maps["eta_edges"], aeta, side="right") - 1, 0, ne - 1)
    x = np.log(pt)
    out = np.empty(pt.size)
    for k in range(ne):
        s = ie == k
        if not s.any():
            continue
        ok = np.isfinite(maps[key][k])
        out[s] = np.interp(x[s], np.log(maps["mean_pt"][k][ok]), maps[key][k][ok])
    return out


def toy(P, rp1, rp2, s1, s2, n1, n2, rng):
    n = P["m"].size
    p1, p2 = P["pt1"] * (1.0 + rng.normal(0.0, 1.0, n) * s1), P["pt2"] * (1.0 + rng.normal(0.0, 1.0, n) * s2)
    f1 = wrap(P["f1"] + P["q1"] * KB * rp1 * (1.0 / p1 - 1.0 / P["pt1"]) + rng.normal(0.0, 1.0, n) * n1)
    f2 = wrap(P["f2"] - P["q1"] * KB * rp2 * (1.0 / p2 - 1.0 / P["pt2"]) + rng.normal(0.0, 1.0, n) * n2)
    T = dict(P, pt1=p1, pt2=p2, f1=f1, f2=f2)
    T["m"] = M0 * mass(p1, P["e1"], f1, p2, P["e2"], f2) / mass(P["pt1"], P["e1"], P["f1"], P["pt2"], P["e2"], P["f2"])
    return T


def read(P, rp1, rp2, s1, s2, n1, n2, seed, nrep):
    """Ten points of the toy, averaged over replicas, and the fits of dc_width to them."""
    reps = []
    for r in range(nrep):
        T = toy(P, rp1, rp2, s1, s2, n1, n2, np.random.default_rng(seed + r))
        wt, ot = W.geometry(T, M0)
        reps.append(W.measure(T["m"], wt, ot, T["grp"], M0, 0.10, 0.0005, None, (0.0, 0.6, 1.2), 5))
    pts = []
    for i in range(len(reps[0])):
        p = dict(reps[0][i])
        p["R"] = float(np.mean([rep[i]["R"] for rep in reps]))
        p["R_error"] = float(math.sqrt(np.mean([rep[i]["R_error"] ** 2 for rep in reps]) / nrep))
        p["mean_abs_w"] = float(np.mean([rep[i]["mean_abs_w"] for rep in reps]))
        pts.append({k: p[k] for k in ("outer_abs_eta", "w_class", "mean_abs_w", "R", "R_error")})
    return pts, W.fits(pts)


def main():
    t0 = time.time()
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    def save(out):
        json.dump(out, open(os.path.join(HERE, "fd_predict%s.json" % TAG), "w", encoding="utf-8"), indent=1)
        open(os.path.join(HERE, "log_predict%s.txt" % TAG), "w", encoding="utf-8").write("\n".join(lines) + "\n")

    out = {"label": "probe, sandbox; data readings are not results", "smoke": SMOKE, "seed": SEED, "replicas": NREP}
    maps = dict(np.load(os.path.join(HERE, "fd_measure_maps.npz")))
    data = json.load(open(os.path.join(DC, "dc_width.json"), encoding="utf-8"))["J/psi"]
    PJ = W.pairs(O.load("charm"), M0 - 0.27, M0 + 0.27)
    core = np.abs(PJ["m"] - M0) < 0.10
    if SMOKE:
        core &= (np.arange(core.size) % 4 == 0)
    P = {k: v[core] for k, v in PJ.items()}
    del PJ
    n = P["m"].size
    a1, a2 = np.abs(P["e1"]), np.abs(P["e2"])
    rp1, rp2 = lookup(maps, "r_p_cm", P["pt1"], a1), lookup(maps, "r_p_cm", P["pt2"], a2)
    s1, s2 = lookup(maps, "sigma_rel_pt", P["pt1"], a1), lookup(maps, "sigma_rel_pt", P["pt2"], a2)
    n1, n2 = lookup(maps, "sigma_dphi_independent", P["pt1"], a1), lookup(maps, "sigma_dphi_independent", P["pt2"], a2)
    allpt, allrp = np.concatenate([P["pt1"], P["pt2"]]), np.concatenate([rp1, rp2])
    out["pairs"] = int(n)
    out["muons_of_the_data_pairs"] = {"pT_quantiles_GeV_5_25_50_75_95": np.quantile(allpt, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
                                      "mean_r_p_cm": float(allrp.mean()), "r_p_quantiles_cm_5_50_95": np.quantile(allrp, [0.05, 0.5, 0.95]).tolist(),
                                      "mean_sigma_rel": float(np.concatenate([s1, s2]).mean()), "mean_sigma_independent_rad": float(np.concatenate([n1, n2]).mean())}
    q = out["muons_of_the_data_pairs"]
    log("%d J/psi pairs of the data in m0 +- 0.10 GeV ; their muons: pT quantiles (5, 25, 50, 75, 95%%) %s GeV ; lever arm from the maps: mean %.2f cm (5%%, 50%%, 95%%: %s) ; "
        "relative resolution %.4f ; independent direction error %.2e rad   (%.0f s)"
        % (n, np.round(q["pT_quantiles_GeV_5_25_50_75_95"], 1).tolist(), q["mean_r_p_cm"], np.round(q["r_p_quantiles_cm_5_50_95"], 1).tolist(), q["mean_sigma_rel"], q["mean_sigma_independent_rad"], time.time() - t0))

    # ---- known answers
    one, zero, flat = np.ones(n), np.zeros(n), np.full(n, 0.012)
    KA = {}
    for key, rp in (("KP1", 7.0), ("KP2", 0.0)):
        pts, f = read(P, rp * one, rp * one, flat, flat, zero, zero, SEED + 100 + int(rp), 1)
        r, e = f["one_parameter"]["r_p_cm"], f["one_parameter"]["r_p_error_cm"]
        ok = (abs(r - 7.0) < 2 * e and abs(r - 7.0) < 0.7) if rp > 0 else (abs(r) < 2 * e and abs(r) < 0.7)
        KA[key] = {"injected_cm": rp, "read_cm": r, "error_cm": e, "chi2": f["one_parameter"]["chi2"], "pass": bool(ok)}
        log("%s  constant lever arm %.0f cm -> %.3f +- %.3f cm (chi2 %.1f / 9) -> %s" % (key, rp, r, e, f["one_parameter"]["chi2"], ok))
    out["known_answers"] = KA
    if not all(v["pass"] for v in KA.values()):
        log("a known answer is not met: the comparison with the data is not made" + (" (smoke: continuing, to exercise the wiring only)" if SMOKE else ""))
        if not SMOKE:
            save(out)
            return

    # ---- the toy with the simulation's maps, and its variants
    V = {}
    for name, args in (("maps", (rp1, rp2, s1, s2, n1, n2)), ("maps, no independent direction noise", (rp1, rp2, s1, s2, zero, zero)),
                       ("maps, resolution x 1.10", (rp1, rp2, 1.1 * s1, 1.1 * s2, n1, n2)), ("maps, lever arm zero", (zero, zero, s1, s2, n1, n2))):
        pts, f = read(P, *args, SEED + 1000 * len(V), NREP)
        V[name] = {"points": pts, "fits": f}
        log("toy %-40s effective lever arm %.3f +- %.3f cm (chi2 %.1f / 9)   (%.0f s)"
            % (name, f["one_parameter"]["r_p_cm"], f["one_parameter"]["r_p_error_cm"], f["one_parameter"]["chi2"], time.time() - t0))
    out["toys"] = V

    # ---- against the data's ten points
    dp, tp = data["points"], V["maps"]["points"]
    log("\noutermost |eta| | |w| data / toy | R data +- err | R toy +- err | (data - toy) / error | one-parameter form at 12.14 cm")
    rows, chi = [], 0.0
    for d, t in zip(dp, tp):
        assert d["outer_abs_eta"] == t["outer_abs_eta"] and d["w_class"] == t["w_class"]
        pull = (d["R"] - t["R"]) / math.hypot(d["R_error"], t["R_error"])
        chi += pull * pull
        rows.append({"outer_abs_eta": d["outer_abs_eta"], "w_class": d["w_class"], "mean_abs_w_data": d["mean_abs_w"], "mean_abs_w_toy": t["mean_abs_w"],
                     "R_data": d["R"], "R_data_error": d["R_error"], "R_toy": t["R"], "R_toy_error": t["R_error"], "pull": pull,
                     "R_one_parameter_form": float(W.shape(data["fits"]["one_parameter"]["r_p_cm"], d["mean_abs_w"]))})
        log("  %.1f-%.1f | %.3f / %.3f | %.4f +- %.4f | %.4f +- %.4f | %+5.2f | %.4f"
            % (d["outer_abs_eta"][0], d["outer_abs_eta"][1], d["mean_abs_w"], t["mean_abs_w"], d["R"], d["R_error"], t["R"], t["R_error"], pull, rows[-1]["R_one_parameter_form"]))
    chi_in = float(sum(r["pull"] ** 2 for r in rows if r["outer_abs_eta"][0] == 0.0))
    chi_out = float(sum(r["pull"] ** 2 for r in rows if r["outer_abs_eta"][0] == 0.6))
    chi_zero = float(sum(((d["R"] - t["R"]) / math.hypot(d["R_error"], t["R_error"])) ** 2 for d, t in zip(dp, V["maps, lever arm zero"]["points"])))
    eff = {k: [v["fits"]["one_parameter"]["r_p_cm"], v["fits"]["one_parameter"]["r_p_error_cm"]] for k, v in V.items()}
    dat = [data["fits"]["one_parameter"]["r_p_cm"], data["fits"]["one_parameter"]["r_p_error_cm"]]
    out["comparison"] = {"rows": rows, "chi2_ten_points": chi, "chi2_inner_class": chi_in, "chi2_outer_class": chi_out, "chi2_against_the_toy_without_the_effect": chi_zero,
                         "effective_lever_arm_cm": eff, "effective_lever_arm_data_cm": dat,
                         "data_one_parameter_chi2": data["fits"]["one_parameter"]["chi2"]}
    log("chi2 data against the toy, nothing fitted: %.1f over 10 points (|eta| < 0.6: %.1f / 5 ; 0.6-1.2: %.1f / 5) ; against the toy without the effect: %.1f"
        % (chi, chi_in, chi_out, chi_zero))
    log("effective lever arm: data %.2f +- %.2f cm ; toy with the simulation's maps %.2f +- %.2f cm" % (dat[0], dat[1], eff["maps"][0], eff["maps"][1]))

    d_noise = eff["maps, no independent direction noise"][0] - eff["maps"][0]
    d_res = eff["maps, resolution x 1.10"][0] - eff["maps"][0]
    T = {"PP1": {"toy_cm": eff["maps"][0], "data_cm": dat[0], "hit": bool(abs(eff["maps"][0] - dat[0]) < 1.5)},
         "PP2": {"chi2": chi, "hit": bool(chi < 40.0)},
         "PP3": {"difference_cm": d_noise, "hit": bool(0.3 <= d_noise <= 2.0)},
         "PP4": {"chi2_outer_class": chi_out, "hit": bool(chi_out < 12.0)},
         "PP5": {"difference_cm": d_res, "hit": bool(abs(d_res) < 0.5)}}
    out["predictions"] = T
    for k, v in T.items():
        log("%s  %s   %s" % (k, "hit " if v["hit"] else "MISS", json.dumps({a: b for a, b in v.items() if a != "hit"})))
    out["wall_s"] = time.time() - t0
    log("done in %.0f s" % out["wall_s"])
    save(out)


if __name__ == "__main__":
    main()
