# -*- coding: utf-8 -*-
"""R4(b) of DESIGN.md: the spectrum fits on the histograms of M u X with the templates redone from the fields that
were solved on the rows of M u X (run 'evg2' of ../2026-12-10_section9_rows/rs_solve.py; templates gi_<line>_rs_evg2.npz
by interp/gi_model.py).  Probe; CPU; data readings are not results.

Nothing new is computed by new code: ev_fit.run (the sub-agent's driver around the existing functions of gi_fit.py /
ni_fit.py; its KE4 reproduced the stored fit results with difference 0.0) is called with other templates.
Cases:   a  stored histograms (M), templates of the main fields (tag _p1)              = (i) of ev_fit_results.json
         b  M u X opposite sign, same-sign arrays as stored, templates of evg2          <- the reading
         c  M u X opposite and same sign, templates of evg2                             (alongside)
         d  stored histograms (M), templates of evg2                                    (what the changed fields do alone)
Known answer KE7 (written before the run): case a recomputed here equals (i) of ev_fit_results.json, difference 0.0.
usage: python -B ev_fit_b.py -> ev_fit_b.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ev_fit as EF  # noqa: E402   (sets GI_TAG=_p1 and imports gi_fit)

GF = EF.GF
NEW_TAG = "_rs_evg2"
MAIN = {"Jpsi": ("Jpsi|rule, SS all", "N"), "psi2S": ("psi2S|rule, SS all", "N"), "Ups": ("Ups|glob, SS all|weighted, reference N", "N"), "Z": ("Z|glob, SS all", "N")}


def pick(res):
    out = {}
    for reg, (conf, var) in MAIN.items():
        c = res["configurations"][conf]
        v = c["variants"][var]
        out[reg] = {"configuration": conf, "variant": var, "excluded_cells": c["excluded_cells"], "combined_delta1e4": v["combined_delta1e4"], "combined_s": v["combined_s"],
                    "sum_fixed_chi2": v["sum_fixed_chi2"], "sum_fixed_ndf": v["sum_fixed_ndf"],
                    "cells": {k: {q: x[q] for q in ("delta1e4", "err_delta1e4", "s", "err_s", "fixed_chi2", "fixed_ndf")} for k, x in v["cells"].items()}}
    return out


def main():
    t0 = time.time()
    D0 = dict(np.load(os.path.join(EF.PROBES, "2026-12-04_network_interpolation", "ni_data.npz")))
    G0 = dict(np.load(os.path.join(EF.INTERP, "gi_data.npz")))
    EN = dict(np.load(os.path.join(HERE, "ev_hist_ni.npz")))
    EG = dict(np.load(os.path.join(HERE, "ev_hist_gi.npz")))
    need = ["Jpsi", "psi2S", "Y1S", "Y2S", "Y3S", "Z"]
    M0 = {l: GF.load_model(l) for l in need}
    GF.TAG = NEW_TAG
    M1 = {l: GF.load_model(l) for l in need}
    GF.TAG = "_p1"
    D2, G2 = dict(D0), dict(G0)
    for reg in ("Jpsi", "psi2S"):
        D2[reg + "_os"] = EN[reg + "_os"]
    for reg in ("Ups", "Z"):
        for ver in ("all", "glob"):
            G2["%s_os_%s" % (reg, ver)] = EG["%s_os_%s" % (reg, ver)]
    D3, G3 = dict(D2), dict(G2)
    for reg in ("Jpsi", "psi2S"):
        D3[reg + "_ss_all"] = EN[reg + "_ss_all"]
    for reg in ("Ups", "Z"):
        for ver in ("all", "glob"):
            G3["%s_ss_%s" % (reg, ver)] = EG["%s_ss_%s" % (reg, ver)]
    full = {"a": EF.run(D0, G0, M0, "a: stored histograms, main templates"), "b": EF.run(D2, G2, M1, "b: M u X opposite sign, templates of evg2"),
            "c": EF.run(D3, G3, M1, "c: M u X both signs, templates of evg2"), "d": EF.run(D0, G0, M1, "d: stored histograms, templates of evg2")}
    stored = json.load(open(os.path.join(HERE, "ev_fit_results.json"), encoding="utf-8"))["runs"]["i_stored"]
    cmp_ = EF.compare(full["a"], stored)
    ke7 = bool(all(v == 0.0 for k, v in cmp_.items() if k not in ("items_compared", "excluded_cells_differ")) and "excluded_cells_differ" not in cmp_)
    out = {"label": "probe; exploratory; spectrum fits under the neighbour selection with the fields re-solved on it", "templates_tag": NEW_TAG,
           "tests": {"KE7": dict(cmp_, **{"pass": ke7})}, "main_configurations": {k: pick(v) for k, v in full.items()}}
    json.dump(out, open(os.path.join(HERE, "ev_fit_b.json"), "w", encoding="utf-8"), indent=1, default=float)
    json.dump(full, open(os.path.join(HERE, "ev_fit_b_full.json"), "w", encoding="utf-8"), indent=1, default=float)
    print("KE7: %s" % json.dumps(out["tests"]["KE7"]), flush=True)
    for reg in MAIN:
        print("%-6s " % reg + " | ".join("%s: delta %+.3f +- %.3f, s %.4f +- %.4f, chi2 %.0f/%d" % (
            k, out["main_configurations"][k][reg]["combined_delta1e4"]["mean"], out["main_configurations"][k][reg]["combined_delta1e4"]["err"],
            out["main_configurations"][k][reg]["combined_s"]["mean"], out["main_configurations"][k][reg]["combined_s"]["err"],
            out["main_configurations"][k][reg]["sum_fixed_chi2"], out["main_configurations"][k][reg]["sum_fixed_ndf"]) for k in "abcd"), flush=True)
    print("done %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
