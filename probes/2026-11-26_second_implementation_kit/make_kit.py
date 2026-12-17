# -*- coding: utf-8 -*-
"""Inputs for an independent second implementation of the G3 fit, and the first implementation's answers.

usage: make_kit.py inputs              writes inputs\\*.npz (what the second implementer may read)
       make_kit.py reference <folder>  writes the first implementation's answers to <folder> (kept away from
                                       the second implementer until its own answers are written)

The inputs are kernel draws made by g3fit3 (seeds below, used nowhere else): generator kinematics after the
symmetry copy, the kernel residual and centre, the reconstructed eta and phi.  The second implementation does
everything after that from the frozen text: layer, bins, statistics, table, C, J, A, V, fit, expected centre.
Sizes are small (the kit tests the arithmetic, not the physics).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "task_book", "G3_payload"))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-22_g3_fit_sandbox"))
sys.stdout.reconfigure(encoding="utf-8")

import g3fit as G  # noqa: E402
import g3fit3 as G3  # noqa: E402
import run_sandbox3 as R  # noqa: E402

SEED = 73950000
N_D = {"Z": 60000, "J": 30000}                       # pairs of the pseudo-data sample
N_GEN = {"Z": 20000, "J": 1000}                      # generator pairs of a reference model and of the model of the fit
N_VM, N_GEN_VM = 24, {"Z": 5000, "J": 300}           # independent small models for V_m
THETA_STAR = {"a_g0": 4.0e-4, "kappa_g1": -0.03, "d_g0": 6.0e-4, "eps_g1": 1.0e-3, "c_g1": -5.0e-4}
PIECE = 4000000                                      # one chunk per block of draws


def chunks_of(model, pool_w=None):
    """The arrays of a model, chunk after chunk joined: per muon (first muons, then second muons) and per pair."""
    s = G.fsh().stack()
    per_mu = {k: [[], []] for k in ("q", "pt_gen", "eta_gen", "phi_gen", "r", "center", "eta_reco", "phi_reco")}
    w = []
    for ch in model["chunks"]:
        n = ch["n"]
        kd = s["L"].kernel_draw(s["kernel"], ch, ch["seed"] + [1])       # the same draw again, to keep its phi
        if not np.array_equal(kd["r"], ch["r"]):
            raise RuntimeError("the kernel draw did not repeat")
        src = {"q": ch["q"].astype(np.int8), "pt_gen": ch["gpt"], "eta_gen": ch["eta"].astype(np.float64),
               "phi_gen": ch["phi"].astype(np.float64), "r": ch["r"], "center": ch["center"], "eta_reco": ch["eta_r"], "phi_reco": kd["phi"]}
        for k, v in src.items():
            per_mu[k][0].append(v[:n]); per_mu[k][1].append(v[n:])
        w.append(np.ones(n) if ch["w"] is None else ch["w"])
    out = {k: np.concatenate(v[0] + v[1]) for k, v in per_mu.items()}
    out["weight"] = np.concatenate(w)
    out["n_pair_draws"] = np.int64(out["weight"].size)
    out["n_generator_pairs"], out["draws_per_pair"], out["sum_of_pair_weights"] = np.int64(model["n_pairs"]), np.int64(model["n_rep"]), np.float64(model["w_total"])
    return out


def build():
    """All models of the kit, as g3fit3 models (deterministic)."""
    G3.setup(2)
    G3.PIECE = PIECE
    pools = R.pools()
    rng = np.random.default_rng([SEED, 1])
    out = {"pools": pools, "data": {}, "ref1": {}, "ref2": {}, "model": {}, "vm": []}
    for i, res in enumerate(("Z", "J")):
        pool = pools[res]
        has_w = "w" in pool and not np.all(pool["w"] == 1.0)
        out["data"][res] = G3.make_model(res, pool, G3.draw_pairs(pool, N_D[res], np.random.default_rng([SEED, 10, i])), [SEED, 11, i], n_rep=1)
        idx = rng.choice(pool["n"], N_GEN[res], replace=False)
        wts = pool["w"][idx] if has_w else None
        out["ref1"][res] = G3.make_model(res, pool, idx, [SEED, 21, i], weights=wts)
        out["ref2"][res] = G3.make_model(res, pool, idx, [SEED, 22, i], weights=wts)
        out["model"][res] = G3.make_model(res, pool, G3.draw_pairs(pool, N_GEN[res], np.random.default_rng([SEED, 30, i])), [SEED, 31, i])
    for r in range(N_VM):
        out["vm"].append({res: G3.make_model(res, pools[res], G3.draw_pairs(pools[res], N_GEN_VM[res], np.random.default_rng([SEED, 40, r, i])),
                                             [SEED, 41, r, i]) for i, res in enumerate(("Z", "J"))})
    return out


def write_inputs():
    k = build()
    d = os.path.join(HERE, "inputs")
    os.makedirs(d, exist_ok=True)
    for name in ("data", "ref1", "ref2", "model"):
        for res in ("Z", "J"):
            np.savez(os.path.join(d, "%s_%s.npz" % (name, res)), **chunks_of(k[name][res]))
    for r, m in enumerate(k["vm"]):
        for res in ("Z", "J"):
            np.savez(os.path.join(d, "vm_%02d_%s.npz" % (r, res)), **chunks_of(m[res]))
    names = G.names()
    np.savez(os.path.join(d, "task.npz"), parameter_names=np.array(names), theta_star=G.theta_array(THETA_STAR), n_d_Z=N_D["Z"], n_d_J=N_D["J"],
             n_vm=N_VM)
    print("written", d, sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)) / 2 ** 20, "MB")


def table_by_text(ref1):
    """The table by the frozen text alone: at least 100 expected pairs and a finite covariance (first reference model at zero)."""
    return {res: (ref1[res]["expect"] >= 100.0) & np.isfinite(ref1[res]["cov"]).all(axis=(1, 2)) for res in ref1}


def write_reference(folder):
    k = build()
    os.makedirs(folder, exist_ok=True)
    prior = R.prior()
    theta_star = G.theta_array(THETA_STAR)
    r1, r2 = {}, {}
    for res in ("Z", "J"):
        for name, dst in (("ref1", r1), ("ref2", r2)):
            m = k[name][res]
            s0 = G3.model_sums(m, None)
            st, cov = G3.stats3(res, s0)
            pm = G3.plus_minus(m)
            with np.errstate(divide="ignore", invalid="ignore"):
                dst[res] = {"stats": st, "cov": cov, "jac": G3.jac_from(res, pm),
                            "expect": float(N_D[res]) * s0[:, 0] / (m["w_total"] * m["n_rep"])}
    used = table_by_text(r1)
    with np.errstate(divide="ignore", invalid="ignore"):
        J, J2 = G.flat({r: r1[r]["jac"] for r in used}, used, tail=2), G.flat({r: r2[r]["jac"] for r in used}, used, tail=2)
        C = G3.covariance3(used, r1)
        S_vm = np.array([G3.stat_vec(m, None, used) for m in k["vm"]])
        alg = G3.algebra(J, J2, C, prior, S_vm)
        err = np.sqrt(np.diag(alg["V_tot"]))
        S_obs = G3.stat_vec(k["data"], theta_star, used)
        fit = G3.fit3(S_obs, lambda t: G3.stat_vec(k["model"], t, used), J, C, prior, err)
        cen = G3.fit3(G3.stat_vec(k["ref2"], theta_star, used), lambda t: G3.stat_vec(k["ref2"], t, used), J, C, prior, err,
                      max_fits=15, tol=1.0e-3)
    out = {"used_Z": used["Z"], "used_J": used["J"], "S_obs": S_obs, "S_ref1_at_zero": G3.stat_vec(k["ref1"], None, used),
           "S_model_at_theta_star": G3.stat_vec(k["model"], theta_star, used), "J": J, "J2": J2, "C": C, "S_vm": S_vm,
           "theta_hat": fit["theta_hat"], "n_fits": fit["n_fits"], "converged": fit["converged"], "chi2": fit["chi2"],
           "m": cen["theta_hat"], "m_n_fits": cen["n_fits"], "prior": prior, "theta_star": theta_star}
    for key in ("F", "A", "V_stat", "V_m", "V_tot", "delivered", "rho"):
        if key in alg:
            out[key] = alg[key]
    out["algebra_keys"] = np.array(sorted(alg.keys()))
    out["fit_keys"] = np.array(sorted(fit.keys()))
    out["pull"] = (fit["theta_hat"] - cen["theta_hat"]) / err
    np.savez(os.path.join(folder, "reference.npz"), **out)
    print("statistics", S_obs.size, "used bins Z", int(used["Z"].sum()), "J", int(used["J"].sum()), "fits", fit["n_fits"], "m fits", cen["n_fits"])
    print("algebra keys", sorted(alg.keys()))
    print("pull", np.round(out["pull"], 3).tolist())


def write_reference_recomputed(folder):
    """The same fit with the rule of 6.3 item 4 wired in (run_sandbox3.recompute_fn on the kit's models): the
    first step of this kit has eps_g1 beyond two prior widths, which the second implementation found."""
    k = build()
    prior, theta_star = R.prior(), G.theta_array(THETA_STAR)
    ref = np.load(os.path.join(folder, "reference.npz"), allow_pickle=True)
    used = {"Z": ref["used_Z"], "J": ref["used_J"]}
    cfg = {"used": used, "which": ("Z", "J"), "n_d": N_D, "prior": prior}
    vm = {res: np.array([G3.model_sums(m[res], None) for m in k["vm"]]) for res in ("Z", "J")}
    rec = R.recompute_fn(cfg, [k["ref1"], k["ref2"]], vm)
    err0 = np.sqrt(np.diag(ref["V_tot"]))
    with np.errstate(divide="ignore", invalid="ignore"):
        fit = G3.fit3(ref["S_obs"], lambda t: G3.stat_vec(k["model"], t, used), ref["J"], ref["C"], prior, err0, recompute=rec)
    out = {"theta_hat": fit["theta_hat"], "n_fits": fit["n_fits"], "chi2": fit["chi2"], "recomputed": fit["recomputed"],
           "J": rec.last["J"], "C": rec.last["C"], "V_tot": rec.last["V_tot"], "moves": np.array(fit["moves"]), "m_not_recomputed": ref["m"]}
    np.savez(os.path.join(folder, "reference_recomputed.npz"), **out)
    print("recomputed", fit["recomputed"], "fits", fit["n_fits"], "moves", np.round(fit["moves"], 4).tolist())


if __name__ == "__main__":
    if sys.argv[1] == "inputs":
        write_inputs()
    elif sys.argv[1] == "reference-recomputed":
        write_reference_recomputed(sys.argv[2])
    else:
        write_reference(sys.argv[2])
