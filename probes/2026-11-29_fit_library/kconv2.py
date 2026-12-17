# -*- coding: utf-8 -*-
"""The same toy, both step solvers, an increasing iteration cap.  Saves the traces for the figure."""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "2026-11-29_background_layer"))
import bg_joint as BJ
import fitlib as FL

CAPS = [2, 4, 8, 16, 40, 80, 200, 400]


def steps_of(truth, rs):
    st = [1e-5, 1e-5]
    for r, t in zip(rs, truth):
        st += [max(float(r["fw"].sum()) * t["N_m"] * 1e-4, 1e-3), max(t["N_c"] * 1e-4, 1e-3), 1e-4, 1e-4]
    return np.array(st)


def par0_of(truth, rs):
    p = [0.0, 1.0]
    for r, t in zip(rs, truth):
        p += [float(r["fw"].sum()) * t["N_m"], t["N_c"], t["k0"], t["k1"]]
    return np.array(p)


def main():
    recs_all = BJ.load()
    out = {"seed": 20261202, "caps": CAPS, "res": {}}
    for res in ("Z", "J"):
        rs = recs_all[res]
        truth = [{"N_m": r["fit"]["N_m"], "N_c": r["fit"]["N_c"],
                  "k0": r["fit"]["k0"], "k1": r["fit"]["k1"]} for r in rs]
        spec = {"pars": ["a", "s"], "free_yield": True, "use_delta": False,
                "N_m0": [r["fit"]["N_m"] for r in rs], "m_res": BJ.MRES[res], "q2_m": BJ.Q2}
        backend = FL.MixtureBackend(res, rs, BJ.MRES[res], BJ.VM[res], BJ.QM, BJ.Q2)
        fit = FL.Fit(res, rs, data=[None] * len(rs), backend=backend, spec=spec)
        rng = np.random.default_rng(20261202)
        toy = [BJ.gen(r, res, rng, t["N_m"], t["N_c"], t["k0"], t["k1"],
                      BJ.A_TRUE[res], BJ.S_TRUE[res]) for r, t in zip(rs, truth)]
        fit.data = toy
        p0 = par0_of(truth, rs)
        st = steps_of(truth, rs)
        out["res"][res] = {"a_true": BJ.A_TRUE[res], "s_true": BJ.S_TRUE[res], "step": {}}
        for step in ("normal", "qr"):
            rows = []
            for cap in CAPS:
                r1 = fit.fit(p0, st, iters=cap, tol=1e-12, refreeze="never", step=step)
                rows.append({"cap": cap, "took": int(r1["iters"]), "a": float(r1["par"][0]),
                             "s": float(r1["par"][1]), "chi2": float(r1["chi2"]),
                             "last_over_sigma": float(r1["last_over_sigma"]),
                             "sig_s": float(np.sqrt(max(r1["cov"][1, 1], 0.0)))})
                print(res, step, cap, rows[-1], flush=True)
            out["res"][res]["step"][step] = rows
    with open(os.path.join(HERE, "kconv2.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("written kconv2.json")


main()
