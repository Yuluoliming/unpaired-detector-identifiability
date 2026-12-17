# -*- coding: utf-8 -*-
"""Data under the rule, model as on 2026-12-04; an intermediate reading, not the redo (probe; CPU; exploratory numbers).

Z and Upsilon fitted with the EXISTING 12-04 templates (ni_<line>.npz: N = 12-04 network model, V1 = twelve parameters, no pass
weights, old fields) against three data versions of gi_data.npz: all | glob | glob, SS all.  Upsilon: pair-pT weighted fit with the
12-04 reference convention (N: reference N; V1: reference V1).  Output gi_fit_results_dataonly.json.
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
NI_DIR = os.path.join(os.path.dirname(os.path.dirname(HERE)), "2026-12-04_network_interpolation")
sys.path.insert(0, NI_DIR)
import ni_fit as NF  # noqa: E402
HF = NF.HF


def main():
    t0 = time.time()
    G = dict(np.load(os.path.join(HERE, "gi_data.npz")))
    M = {l: NF.load_model(l) for l in ("Y1S", "Y2S", "Y3S", "Z")}
    dsel = lambda reg, n: {"all": (G[reg + "_os_all"], G[reg + "_ss_all"]), "glob": (G[reg + "_os_glob"], G[reg + "_ss_glob"]),
                           "glob, SS all": (G[reg + "_os_glob"], G[reg + "_ss_all"])}[n]
    conf = []
    for dn in ("all", "glob", "glob, SS all"):
        o, s = dsel("Z", dn)
        conf.append(("Z|%s|N, V1" % dn, "Z", ["N", "V1"], False, None, o, s))
        o, s = dsel("Ups", dn)
        conf.append(("Ups|%s|weighted, reference N" % dn, "Ups", ["N"], True, "N", o, s))
        conf.append(("Ups|%s|weighted, reference V1" % dn, "Ups", ["V1"], True, "V1", o, s))
    tasks, meta = [], {}
    for name, reg, vs, wt, ref, osd, ssd in conf:
        B = NF.build(reg, vs, wt, ref, osd, ssd, M)
        meta[name] = B
        for c, d in B["cells"].items():
            tasks.append((name, c, d["os"], d["ss"], B["fe"], d["T"], d["T2"], d["poles"], B["de"], B["x"]))
    got = {}
    with ProcessPoolExecutor(int(os.environ.get("NI_WORKERS", "10"))) as ex:
        for name, c, out in ex.map(NF.work, tasks):
            got.setdefault(name, {})[c] = out
    res = {"label": "data under the rule, model as on 2026-12-04; an intermediate reading, not the redo", "configurations": {}}
    for name, reg, vs, wt, ref, _, _ in conf:
        cells = got[name]
        # excluded cells: per configuration (this config's variants), as ni_fit does
        excl = sorted({str(c) for v in vs for c in cells if cells[c][v][0]["at_bound"] or not np.isfinite(cells[c][v][0]["err_delta1e4"])
                       or not np.isfinite(cells[c][v][0]["err_s"])}, key=int)
        rv = {}
        for v in vs:
            rc = {str(c): cells[c][v][0] for c in cells}
            use = [k for k in rc if k not in excl]
            r = {"combined_delta1e4": HF.combine([rc[k]["delta1e4"] for k in use], [rc[k]["err_delta1e4"] for k in use]),
                 "combined_s": HF.combine([rc[k]["s"] for k in use], [rc[k]["err_s"] for k in use]),
                 "sum_fixed_chi2": float(sum(rc[k]["fixed_chi2"] for k in rc)), "sum_fixed_ndf": int(sum(rc[k]["fixed_ndf"] for k in rc)),
                 "sum_fixed_chi2_cells_used": float(sum(rc[k]["fixed_chi2"] for k in use)), "sum_fixed_ndf_cells_used": int(sum(rc[k]["fixed_ndf"] for k in use)),
                 "cells": {k: {"delta1e4": rc[k]["delta1e4"], "err_delta1e4": rc[k]["err_delta1e4"], "s": rc[k]["s"], "err_s": rc[k]["err_s"],
                               "fixed_chi2": rc[k]["fixed_chi2"], "fixed_ndf": rc[k]["fixed_ndf"], "at_bound": bool(rc[k]["at_bound"])} for k in rc}}
            rv[v] = r
        res["configurations"][name] = {"region": reg, "reference": ref, "excluded_cells": excl, "variants": rv}
    json.dump(res, open(os.path.join(HERE, "gi_fit_results_dataonly.json"), "w", encoding="utf-8"), indent=1, default=float)
    print("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
