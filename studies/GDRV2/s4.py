# -*- coding: utf-8 -*-
"""S4: the pseudo-experiments of one run group (README section 4, S4).

    python s4.py <run name> [<run name> ...]

One file per run: OUT\\pe\\<name>.npz (and a copy OUT\\pe_<name>.npz, because the two documents name the path
differently).  The seeds: the run's seed is 81300000 + 1000 index; pseudo-experiment b uses the list
[run seed, b] and hands it on as the frozen library's one_pe does -- data seed + [1, i], model seed + [2, i].
"""
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import driver as D
import g3fit3 as G3
import g3fit as G

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
if not ARGS:
    raise SystemExit("usage: s4.py <run name> [<run name> ...]")
with open(os.path.join(D.OUT, "centres.json"), encoding="utf-8") as fh:
    CENT = json.load(fh)
os.makedirs(os.path.join(D.OUT, "pe"), exist_ok=True)

D.setup()
pools_h, pools_d = D.pools()
CFG = {}


def config_of(name):
    c = CENT["runs"][name]["config"]
    if c not in CFG:
        CFG[c] = D.build(c)
    return CFG[c]


for name in ARGS:
    rec = CENT["runs"][name]
    if not rec["active"]:
        print("run", name, "is not active in the table", flush=True)
        continue
    cfg = config_of(name)
    which = cfg["which"]
    theta_star = np.asarray(rec["theta"], dtype=np.float64)
    m = np.asarray(rec["m"], dtype=np.float64)
    run_seed = int(rec["seed"])
    n_pe = int(rec["n_pe"])
    out = {k: [] for k in ("b", "theta_hat", "chi2", "n_fits", "converged", "recomputed", "n_dropped",
                           "err", "evals", "time")}
    t_run = time.time()
    for b in range(n_pe):
        t0 = time.time()
        seed = [run_seed, int(b)]
        obs = {res: __import__("g3fit3_gpu").pseudo_data(res, pools_d[res], cfg["n_d"][res], theta_star,
                                                        seed + [1, i])
               for i, res in enumerate(which)}
        models = {res: __import__("g3fit3_gpu").model_for_pe(res, pools_d[res], seed + [2, i])
                  for i, res in enumerate(which)}
        cb = D.recompute_cb(cfg)
        fit = G3.fit3(G.flat(obs, cfg["used"]), D.stat_fn_of(cfg, models), cfg["J"], cfg["C"], cfg["prior"],
                      cfg["err"], recompute=cb)
        for k in ("theta_hat", "chi2", "n_fits", "converged", "recomputed", "n_dropped", "err", "evals"):
            out[k].append(fit[k])
        out["b"].append(b)
        out["time"].append(time.time() - t0)
        __import__("g3fit3_gpu").free(*models.values())
        if b % 10 == 0:
            print("  %s pe %d/%d  fits %d conv %d recomputed %d  %.1f s" %
                  (name, b + 1, n_pe, fit["n_fits"], fit["converged"], fit["recomputed"], time.time() - t0),
                  flush=True)
    data = {"b": np.array(out["b"], dtype=np.int64), "theta_hat": np.array(out["theta_hat"]),
            "chi2": np.array(out["chi2"]), "n_fits": np.array(out["n_fits"], dtype=np.int64),
            "converged": np.array(out["converged"], dtype=bool),
            "recomputed": np.array(out["recomputed"], dtype=bool),
            "n_dropped": np.array(out["n_dropped"], dtype=np.int64),
            "err": np.array(out["err"]), "evals": np.array(out["evals"], dtype=np.int64),
            "theta_star": theta_star, "m": m, "seed": np.array([run_seed, -1], dtype=np.int64),
            "config": np.array([cfg["name"]])}
    p1 = os.path.join(D.OUT, "pe", name + ".npz")
    np.savez(p1, **data)
    np.savez(os.path.join(D.OUT, "pe_" + name + ".npz"), **data)
    print("run %-16s %d pe in %.0f s  max %.1f s/pe  converged %d/%d  recomputed %d" %
          (name, n_pe, time.time() - t_run, max(out["time"]), int(np.sum(out["converged"])), n_pe,
           int(np.sum(out["recomputed"]))), flush=True)
