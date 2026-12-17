# -*- coding: utf-8 -*-
"""Errors of the class readings of fd_forward.py, and the lever-arm scale the J/psi group rows ask for (probe; GPU).

Label: probe, sandbox; my check (Fable).  Added after fd_forward.py had run: its json gives the "asymmetry"
(ln of the variance ratio data / model, rows above minus rows below) without an error.  Nothing here is refitted;
the fields are those of record (ds_apply_fields.npz, eps_n2.0), the data rows and weights those of fd_forward.py.

Per group row g of a class:  rho_g = variance(data) / variance(model),  error e_g / variance(model), with
e_g = 1 / sqrt(w_v) (data's Poisson error of the background-subtracted window variance, inflated by the model's
effective pairs, as in nd_step2.BlockD.data).  Class reading, two ways:
    unweighted   mean of rho_g over the rows (what nd_vtx_run.classes and fd_forward.py report)
    weighted     inverse-variance mean of rho_g
asymmetry = ln(reading above) - ln(reading below); error by propagation.
Lever-arm scale the rows ask for, per driver:  lambda = asymmetry(off) / (asymmetry(off) - asymmetry(driver)),
i.e. the factor on the simulation's lever arms at which the asymmetry would vanish if the induced asymmetry is
linear in the lever arm (checked with the run "x0.88" of fd_forward.py: 0.0917 / 0.1045 = 0.877 for 0.878).

Known answer (written before the run): the unweighted readings of "off" and "sim" equal those of fd_forward.json
to 1e-9.
Written before the run (2026-12-04; probability):
  PE1 (0.70)  error of the unweighted asymmetry of "off" between 0.002 and 0.005 (my estimate from the rows' chi2: 0.003).
  PE2 (0.60)  weighted and unweighted asymmetry of "off" agree within 0.010.
  PE3 (0.55)  lambda of the driver "sim" (unweighted) between 0.85 and 0.97, and more than 2 of its errors below 1.
usage: python -B fd_class_errors.py -> fd_class_errors.json
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fd_forward as FF  # noqa: E402

ND, P, DA, DS, NP = FF.ND, FF.P, FF.DA, FF.DS, FF.NP


def rows_of(B, x, d):
    st = B.stats(x)
    n = lambda t: t.cpu().numpy()
    ok = d["ok"]
    with np.errstate(divide="ignore", invalid="ignore"):
        e_v = np.where(ok, 1.0 / np.sqrt(np.maximum(n(d["w_v"]), 1e-300)), np.nan)
    return n(d["y_v"]) / n(st["v"]), e_v / n(st["v"]), ok, B.gkey % NP


def readings(B, x, d):
    rho, err, ok, dph = rows_of(B, x, d)
    out = {}
    for name, sel in (("same", dph == 0), ("above", dph == 1), ("below", dph == NP - 1)):
        s = ok & sel
        w = 1.0 / err[s] ** 2
        out[name] = {"rows": int(s.sum()), "unweighted": float(rho[s].mean()), "unweighted_error": float(np.sqrt((err[s] ** 2).sum()) / s.sum()),
                     "weighted": float((w * rho[s]).sum() / w.sum()), "weighted_error": float(1.0 / math.sqrt(w.sum())),
                     "chi2_about_the_weighted_mean": float((w * (rho[s] - (w * rho[s]).sum() / w.sum()) ** 2).sum())}
    for kind in ("unweighted", "weighted"):
        a, b = out["above"], out["below"]
        out["asymmetry_" + kind] = math.log(a[kind] / b[kind])
        out["asymmetry_%s_error" % kind] = math.hypot(a[kind + "_error"] / a[kind], b[kind + "_error"] / b[kind])
    return out


def main():
    log = lambda s: print(s, flush=True)
    maps = dict(np.load(os.path.join(HERE, "fd_measure_maps.npz")))
    x0 = FF.T64(np.load(os.path.join(DS, "ds_apply_fields.npz"))["eps_n2p0"])
    path = ND.NJ.RES["J"]["cache"]
    chain = FF.Chain3(path, maps)
    net, sc = P.load_net(os.path.join(DS, "ds_pass_net.pt"))
    k = DA.model_kinematics(path)
    chain.w = chain.w * FF.T64(DA.eps_net(net, sc, k["D"], k["ptp"], k["ptn"], k["ep"], k["en"]))
    bj = ND.BlockD("J", chain=chain, var="_rule")
    dj = bj.data(2)
    out = {"label": "probe, sandbox; data readings are not results", "runs": {}}
    for name, kw in (("off", dict(mode="off")), ("sim", dict(mode="sim")), ("all", dict(mode="all")), ("weak", dict(mode="weak")), ("x0.88", dict(mode="sim", lever=12.14 / 13.82))):
        FF.configure(bj, x0, **kw)
        out["runs"][name] = r = readings(bj, x0, dj)
        log("%-6s same %.4f +- %.4f | above %.4f +- %.4f (weighted %.4f +- %.4f) | below %.4f +- %.4f (weighted %.4f +- %.4f) | asymmetry %+.4f +- %.4f (weighted %+.4f +- %.4f)"
            % (name, r["same"]["unweighted"], r["same"]["unweighted_error"], r["above"]["unweighted"], r["above"]["unweighted_error"], r["above"]["weighted"], r["above"]["weighted_error"],
               r["below"]["unweighted"], r["below"]["unweighted_error"], r["below"]["weighted"], r["below"]["weighted_error"],
               r["asymmetry_unweighted"], r["asymmetry_unweighted_error"], r["asymmetry_weighted"], r["asymmetry_weighted_error"]))
    FF.configure(bj, x0, mode="off")
    R = out["runs"]
    lam = {}
    for kind in ("unweighted", "weighted"):
        a0, e0 = R["off"]["asymmetry_" + kind], R["off"]["asymmetry_%s_error" % kind]
        lam[kind] = {n: {"lambda": a0 / (a0 - R[n]["asymmetry_" + kind]), "error": e0 / (a0 - R[n]["asymmetry_" + kind])} for n in ("sim", "all", "weak", "x0.88")}
        log("lever-arm scale the rows ask for (%s): %s" % (kind, " ; ".join("%s %.3f +- %.3f" % (n, v["lambda"], v["error"]) for n, v in lam[kind].items())))
    out["lever_arm_scale"] = lam
    F = json.load(open(os.path.join(HERE, "fd_forward.json"), encoding="utf-8"))["forward"]
    names = {"same": "same_phi_bin", "above": "mu_minus_one_bin_above", "below": "mu_minus_one_bin_below"}
    ka = max(abs(R[n][c]["unweighted"] - F[n]["classes"][names[c]]["variance_data_over_model"]) for n in ("off", "sim") for c in names)
    out["known_answer"] = {"largest_difference_to_fd_forward": ka, "pass": bool(ka < 1e-9)}
    ls = lam["unweighted"]["sim"]
    out["predictions"] = {
        "PE1": {"error": R["off"]["asymmetry_unweighted_error"], "hit": bool(0.002 <= R["off"]["asymmetry_unweighted_error"] <= 0.005)},
        "PE2": {"unweighted": R["off"]["asymmetry_unweighted"], "weighted": R["off"]["asymmetry_weighted"],
                "hit": bool(abs(R["off"]["asymmetry_unweighted"] - R["off"]["asymmetry_weighted"]) < 0.010)},
        "PE3": {"lambda_sim": ls["lambda"], "error": ls["error"], "hit": bool(0.85 <= ls["lambda"] <= 0.97 and (1.0 - ls["lambda"]) > 2.0 * ls["error"])}}
    log("known answer: largest difference to fd_forward.json %.1e -> %s" % (ka, ka < 1e-9))
    log("predictions: " + json.dumps(out["predictions"]))
    json.dump(out, open(os.path.join(HERE, "fd_class_errors.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
