# -*- coding: utf-8 -*-
"""Which J/psi group rows ask for which lever-arm scale?  (probe; GPU; exploratory, added after fd_class_errors.py)

Label: probe, sandbox; my check (Fable).  No prediction was written for this look: fd_class_errors.py had shown that
the precision-weighted and the unweighted class readings ask for different scales of the simulation's lever arm
(driver "all": 1.00 +- 0.04 against 0.84 +- 0.06), and this script only shows where the difference sits.
Rows "mu- one phi bin above / below" at the fields of record, split by the outermost |eta| bin of the two muons
(0: < 0.6, 1: 0.6-1.2, 2: 1.2-1.8, 3: 1.8-2.4) and by whether the two muons are on the same side in eta.
Per class: inverse-variance mean of variance(data) / variance(model) for the rows above and below, the asymmetry
ln(above / below) and the scale lambda = asymmetry(off) / (asymmetry(off) - asymmetry(driver)).
usage: python -B fd_class_by_eta.py -> fd_class_by_eta.json
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fd_forward as FF  # noqa: E402
import fd_class_errors as CE  # noqa: E402

ND, P, DA, DS, NP, NE = FF.ND, FF.P, FF.DA, FF.DS, FF.NP, FF.NE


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
    iep, ien, dph = bj.gkey // (NE * NP), (bj.gkey // NP) % NE, bj.gkey % NP
    cls = lambda i: np.where(i < 4, 3 - i, i - 4)
    outer = np.maximum(cls(iep), cls(ien))
    R = {}
    for name, kw in (("off", dict(mode="off")), ("sim", dict(mode="sim")), ("all", dict(mode="all")), ("weak", dict(mode="weak"))):
        FF.configure(bj, x0, **kw)
        R[name] = CE.rows_of(bj, x0, dj)[:2]
    FF.configure(bj, x0, mode="off")
    ok = dj["ok"]
    S0 = dj["S0"]
    out = {"label": "probe, sandbox, exploratory; data readings are not results", "classes": {}, "rows": []}
    for g in np.flatnonzero(ok & ((dph == 1) | (dph == NP - 1))):
        out["rows"].append({"eta_bin_plus": int(iep[g]), "eta_bin_minus": int(ien[g]), "above": bool(dph[g] == 1), "signal_pairs": float(S0[g]),
                            "ratio_off": float(R["off"][0][g]), "ratio_error": float(R["off"][1][g]), "ratio_sim": float(R["sim"][0][g]), "ratio_all": float(R["all"][0][g]),
                            "ratio_weak": float(R["weak"][0][g])})

    def asym(name, sel):
        rho, err = R[name]
        o = {}
        for key, d in (("above", 1), ("below", NP - 1)):
            s = ok & sel & (dph == d)
            if not s.any():
                return None
            w = 1.0 / err[s] ** 2
            o[key] = ((w * rho[s]).sum() / w.sum(), 1.0 / math.sqrt(w.sum()), int(s.sum()), float(S0[s].sum()))
        a = math.log(o["above"][0] / o["below"][0])
        return a, math.hypot(o["above"][1] / o["above"][0], o["below"][1] / o["below"][0]), o

    sets = [("all rows", np.ones(outer.size, bool))] + [("outermost |eta| bin %d" % c, outer == c) for c in range(4)] + \
           [("|eta| < 1.2, both", outer <= 1), ("|eta| >= 1.2, outermost", outer >= 2)]
    for label, sel in sets:
        a0 = asym("off", sel)
        if a0 is None:
            continue
        rec = {"rows_above": a0[2]["above"][2], "rows_below": a0[2]["below"][2], "pairs_above": a0[2]["above"][3], "pairs_below": a0[2]["below"][3],
               "ratio_above_off": a0[2]["above"][0], "ratio_below_off": a0[2]["below"][0], "asymmetry_off": a0[0], "asymmetry_error": a0[1], "lambda": {}}
        for n in ("sim", "all", "weak"):
            an = asym(n, sel)
            rec["asymmetry_" + n] = an[0]
            rec["lambda"][n] = [a0[0] / (a0[0] - an[0]), a0[1] / abs(a0[0] - an[0])]
        out["classes"][label] = rec
        log("%-26s rows %2d + %2d, pairs %7.0f + %7.0f | off: above %.4f below %.4f asymmetry %+.4f +- %.4f | residual asymmetry sim %+.4f all %+.4f weak %+.4f | scale asked: sim %.3f +- %.3f, all %.3f +- %.3f, weak %.3f +- %.3f"
            % (label, rec["rows_above"], rec["rows_below"], rec["pairs_above"], rec["pairs_below"], rec["ratio_above_off"], rec["ratio_below_off"], rec["asymmetry_off"], rec["asymmetry_error"],
               rec["asymmetry_sim"], rec["asymmetry_all"], rec["asymmetry_weak"], *rec["lambda"]["sim"], *rec["lambda"]["all"], *rec["lambda"]["weak"]))
    json.dump(out, open(os.path.join(HERE, "fd_class_by_eta.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
