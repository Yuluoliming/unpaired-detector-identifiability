# -*- coding: utf-8 -*-
"""S2: the configurations of the frozen text (6.1, 6.3), their numbers, and the 6.6 item 0(f) difference."""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import driver as D
import g3fit3 as G3
import g3fit as G

D.setup()
D.references()
print("prior", D.PRIOR.tolist())

out = {"prior": {"sigma": D.PRIOR.tolist(), "names": D.NAMES}, "configurations": {}}
for name in ("K", "S", "Z", "F", "D"):
    cfg = D.build_F() if name == "F" else D.build(name)
    D.save_config(cfg)
    alg = cfg["alg"]
    F, T, A = alg["F"], cfg["T"], alg["A"]
    Pinv = np.diag(1.0 / cfg["prior"] ** 2)
    Q = F - T + Pinv
    ev = np.linalg.eigvalsh(Q)
    err_my = np.sqrt(np.diag(np.linalg.inv(Q)))
    fc = G.forecast([(F, T)], cfg["prior"], factor=1.0)
    err_lib = np.asarray(fc["post_err"], dtype=np.float64)
    d_path = float(np.max(np.abs(err_my / err_lib - 1.0)))
    rec = {"which": cfg["which"], "n_d": {k: (None if v is None else int(v)) for k, v in cfg["n_d"].items()},
           "n_stat": cfg["n_stat"], "n_stat_total": int(cfg["J"].shape[0]), "nu": int(cfg["J"].shape[0] - 12),
           "ratio_tot_over_stat": [float(cfg["ratio"].min()), float(cfg["ratio"].max())],
           "delivered": cfg["delivered"].tolist(), "rho": (cfg["delivered"] / cfg["prior"]).tolist(),
           "err": cfg["err"].tolist(), "V_m_over_V_stat": float(np.max(np.diag(alg["V_m"]) / np.diag(alg["V_stat"]))),
           "A_min_eig": float(ev.min()), "Q_min_eig": float(np.linalg.eigvalsh(Q).min()),
           "known_answer_0f": {"err_mine": err_my.tolist(), "err_lib": err_lib.tolist(),
                               "max_rel_diff": d_path, "limit": 0.02, "pass": bool(d_path < 0.02)},
           "table_cells": {res: sorted(set((np.flatnonzero(cfg["used"][res]) // (G.fsh().N_PHI * G.fsh().N_CLS[res])).tolist()))
                           for res in cfg["which"]},
           "noise_of_J_trace": float(np.trace(T)),
           "F_minus_T_over_F": float(np.linalg.eigvalsh(np.linalg.solve(F, F - T)).min())}
    out["configurations"][name] = rec
    print(name, "n_stat", rec["n_stat"], "total", rec["n_stat_total"], "nu", rec["nu"],
          "sqrt(Vtot/Vstat)", [round(v, 3) for v in rec["ratio_tot_over_stat"]],
          "0(f)", "%.2e" % d_path, "Q min eig", "%.2e" % rec["Q_min_eig"],
          "V_m/V_stat max", round(rec["V_m_over_V_stat"], 3))
    if name == "K":
        print("   rho", np.round(rec["rho"], 3).tolist())
        print("   err ", ["%.2e" % v for v in rec["err"]])

# F as 6.2 names it (out1/out2 and the table of the small sample) against my first reading of it (the
# reference pair ref1/ref2 and a table of its own): the two are reported side by side
cfgF = D.build("F", ref_pair=("ref1", "ref2"))
algF = cfgF["alg"]
QF = algF["F"] - cfgF["T"] + np.diag(1.0 / cfgF["prior"] ** 2)
err_out = np.sqrt(np.diag(np.linalg.inv(QF)))
err_ref = out["configurations"]["F"]["known_answer_0f"]["err_mine"]
out["config_F_first_reading"] = {"note": "the full-simulation configuration built from ref1/ref2 with a table "
                                          "of its own (my first reading); 6.2 names the reference model of the "
                                          "pairs outside world F and the table of the small sample, which is "
                                          "cfg_F.npz",
                                 "err": err_out.tolist(), "n_stat": cfgF["n_stat"],
                                 "max_rel_diff_to_the_named_configuration": float(np.max(np.abs(err_out / err_ref - 1.0))),
                                 "Q_min_eig": float(np.linalg.eigvalsh(QF).min())}
print("config F first reading: n_stat", cfgF["n_stat"], "max rel diff to the named one",
      out["config_F_first_reading"]["max_rel_diff_to_the_named_configuration"])

D.save_config(D.build_F())
with open(D.OUT + r"\S2_configs.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1)
print("wrote S2_configs.json")

