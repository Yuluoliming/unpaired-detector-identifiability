# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): up to which softer-muon pT may the table U be free?

z_u_absorption_check.py: with all bins of U free, a scale difference of 1e-3 between the data and the kernel is
absorbed to 10% (3 statistical errors of a); with U free only below 30 GeV, to less than 1%.  That run had a
made-up efficiency that was exactly 1 above 30 GeV, so closing U at 30 GeV cost nothing.  In the data the ratio
keeps rising by about 2% between 25 and 40 GeV (z_softer_muon_turn_on.py).  Two costs pull against each other:
   closing U early : what is efficiency above the boundary is not described ;
   closing U late  : scale and resolution differences are absorbed.
Both are computed here as a function of the boundary P_U, in the statistical errors of the parameters.

 pseudo-data  as in z_u_absorption_check.py, but the efficiency of the softer muon is the DATA's measured curve:
              the coarse-bin ratio of z_softer_muon_turn_on.json, joined by straight lines between the bins'
              centres, 0 below 8 GeV, flat from 37.5 GeV up (= 1).  This is the worst case for closing early: the
              whole rise up to 40 GeV is taken to be efficiency.
 P_U          20, 22, 25, 30, 35, 40 GeV, and all bins free.
 scenarios    zero ; a = +1e-3 in both groups ; kappa = +0.07 in both groups.
 reading      shift of the fitted parameters, as in z_u_absorption_check.py.  Line: 0.32 statistical errors.

Written before looking (2026-11-28, 15:05):
 S1  the extra shift of a_g0 under the a injection grows with P_U; below 0.32 errors for P_U <= 30, above for
     P_U = 40 and for all bins free.  Probability 0.6.
 S2  zero scenario: the shift of a_g0 is beyond 0.32 errors at P_U = 20 and within at P_U >= 30.  Probability 0.5.
 S3  there is at least one P_U at which all twelve parameters are within 0.32 errors in all three scenarios.
     Probability 0.4.

usage: python -B z_u_boundary_scan.py     (GPU)
"""
import gc
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import z_u_absorption_check as C  # noqa: E402

Z1, Z2, GG, G3, DA = C.Z1, C.Z2, C.GG, C.G3, C.DA
NPT, NY, NU, PARS, LINE = C.NPT, C.NY, C.NU, C.PARS, C.LINE
P_U = (20.0, 22.0, 25.0, 30.0, 35.0, 40.0, np.inf)
SCEN = ("zero", "a", "kappa")


def efficiency():
    with open(os.path.join(HERE, "z_softer_muon_turn_on.json"), encoding="utf-8") as f:
        co = json.load(f)["coarse"]
    e, r = np.array(co["edges"]), np.array(co["ratio"])
    c = 0.5 * (e[1:] + e[:-1])
    keep = c <= 37.5
    x, y = c[keep], r[keep] / r[keep][-1]
    return lambda lo: np.where(lo >= 8.0, np.interp(lo, x, y), 0.0), x, y


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    eff, x, y = efficiency()
    print("the efficiency of the pseudo-data (softer muon pT : value): " + " ".join("%g:%.3f" % (a, b) for a, b in zip(x, y)))
    truth = lambda g: (1.0 + g["pt"] / 50.0) ** -0.5 * (1.0 - 0.1 * g["absy"]) * eff(g["lo"])
    files = sorted(glob.glob(os.path.join(Z1.DATA, "part_*.bin")))
    n_data = float(np.load(os.path.join(HERE, "z_softer_muon_turn_on.npz"))["d_total"])
    cfg = np.load(os.path.join(DA.PARTS, "config_D.npz"), allow_pickle=True)
    used = cfg["used_Z"]
    nz = 3 * int(used.sum())
    proj = (cfg["Ainv"] @ cfg["J"].T @ np.linalg.inv(cfg["C"]))[:, :nz]
    err = np.sqrt(np.diag(cfg["V_stat"]))
    flat = lambda s: G3.stats3("Z", s)[0][used].reshape(-1)
    GG.setup()

    b = Z1.rows(files[24:48])
    wb_rows = truth(Z2.gen_of(b))
    mD = C.indexed_model(Z1.pool_of(b), [74260901], 1)
    del b
    targets = {}
    for sc in SCEN:
        kb = C.kernel_pairs(mD, C.theta_of(sc))
        wb = wb_rows[kb["idx"]]
        wb = wb * (n_data / wb.sum())
        targets[sc] = (np.bincount(Z1.tbin(kb["pt"], kb["absy"]), weights=wb, minlength=NPT * NY), np.bincount(Z2.ubin(kb["lo"], kb["hi"]), weights=wb, minlength=NU))
    GG.free(mD)
    del mD, wb_rows, kb, wb
    gc.collect()
    torch.cuda.empty_cache()

    a = Z1.rows(files[:24])
    gen = Z2.gen_of(a)
    pool = Z1.pool_of(a)
    w_true = truth(gen)
    del a
    mK = C.indexed_model(pool, [74260902], 1)
    kp = C.kernel_pairs(mK, None)
    GG.free(mK)
    del mK
    gc.collect()
    torch.cuda.empty_cache()
    found = {}
    for sc in SCEN:
        for p in P_U:
            tb = C.TablesBelow(gen, kp, np.ones(gen["pt"].size), p)
            tb.fit(*targets[sc])
            found[sc, p] = tb.rows()
    del kp
    gc.collect()

    mS = C.indexed_model(pool, [74260903], 2)
    st = {sc: C.sums(mS, w_true, C.theta_of(sc)) for sc in SCEN}
    res = {"P_U": [None if np.isinf(p) else p for p in P_U], "efficiency": {"pt": x.tolist(), "value": y.tolist()}, "stat_error": dict(zip(PARS, err.tolist())), "line": LINE, "shift_in_errors": {}, "per_class": {}}
    for sc in SCEN:
        res["shift_in_errors"][sc] = {}
        for p in P_U:
            sf = C.sums(mS, found[sc, p], C.theta_of(sc))
            key = "all" if np.isinf(p) else "%g" % p
            res["shift_in_errors"][sc][key] = (-(proj @ (flat(sf) - flat(st[sc]))) / err).tolist()
            res["per_class"]["%s | %s" % (sc, key)] = C.per_class(sf, st[sc], n_data)[0]
    keys = ["all" if np.isinf(p) else "%g" % p for p in P_U]
    for sc in SCEN:
        print("\n=== scenario %s: shift of the fitted parameters in statistical errors, by the boundary of U ===" % sc)
        print("%-9s " % "P_U" + " ".join("%7s" % k for k in keys))
        for i, pn in enumerate(PARS):
            print("%-9s " % pn + " ".join("%+7.2f" % res["shift_in_errors"][sc][k][i] for k in keys))
        print("%-9s " % "largest" + " ".join("%7.2f" % np.abs(res["shift_in_errors"][sc][k]).max() for k in keys))
        for stat in ("mean", "variance", "Q"):
            print("%-9s " % ("cls " + stat[:4]) + " ".join("%+7.2f" % res["per_class"]["%s | %s" % (sc, k)][stat] for k in keys))
    print("\n=== largest shift over the twelve parameters and the three scenarios ===")
    print("%-9s " % "P_U" + " ".join("%7s" % k for k in keys))
    big = [max(np.abs(res["shift_in_errors"][sc][k]).max() for sc in SCEN) for k in keys]
    print("%-9s " % "largest" + " ".join("%7.2f" % v for v in big))
    res["largest_over_parameters_and_scenarios"] = dict(zip(keys, [float(v) for v in big]))
    with open(os.path.join(HERE, "z_u_boundary_scan.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
