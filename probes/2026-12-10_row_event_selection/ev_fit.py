# -*- coding: utf-8 -*-
"""S4: spectrum fits of the main configuration (tag _p1, templates of gi_model.py) on (i) the stored histograms, (ii) opposite sign of M u X,
(iii) opposite and same sign of M u X.  The body of gi_fit.main (mode new) with the data arrays passed in; build, work, combine are the existing
functions, nothing in interp/ is written.
usage: python -B ev_fit.py
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ["GI_FIT_MODE"] = "new"
os.environ["GI_TAG"] = "_p1"
os.environ.pop("GI_SMOKE", None)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
INTERP = os.path.join(PROBES, "2026-12-09_global_track_rule", "interp")
sys.path.insert(0, INTERP)
import gi_fit as GF  # noqa: E402
NF, HF = GF.NF, GF.HF
sys.stdout.reconfigure(encoding="utf-8")


def run(D, G, M, label):
    t0 = time.time()
    have = lambda vs, reg: [v for v in vs if all(v in M[l]["h"] for l in GF.LINES[reg])]
    dsel = lambda reg, name: {"all": (G[reg + "_os_all"], G[reg + "_ss_all"]), "glob": (G[reg + "_os_glob"], G[reg + "_ss_glob"]),
                              "glob, SS all": (G[reg + "_os_glob"], G[reg + "_ss_all"])}[name]
    conf = []
    for reg in ("Jpsi", "psi2S"):
        conf.append((reg + "|rule, SS all", reg, have(NF.CHARM, reg), False, None, D[reg + "_os"], D[reg + "_ss_all"]))
    for dn in ("glob", "glob, SS all", "all"):
        o, s = dsel("Z", dn)
        conf.append(("Z|" + dn, "Z", have(["V0", "V1", "V1p", "N", "Nnp"], "Z"), False, None, o, s))
        o, s = dsel("Ups", dn)
        conf.append(("Ups|%s|weighted, reference N" % dn, "Ups", have(["N", "Nnp"], "Ups"), True, "N", o, s))
        conf.append(("Ups|%s|weighted, reference V1p" % dn, "Ups", have(["V1p"], "Ups"), True, "V1p", o, s))
        conf.append(("Ups|%s|weighted, reference V1" % dn, "Ups", have(["V0", "V1"], "Ups"), True, "V1", o, s))
        conf.append(("Ups|%s|no weight" % dn, "Ups", have(["V1p", "V1", "N", "Nnp"], "Ups"), False, None, o, s))
    tasks = []
    for name, reg, vs, wt, ref, osd, ssd in conf:
        B = NF.build(reg, vs, wt, ref, osd, ssd, M)
        for c, d in B["cells"].items():
            tasks.append((name, c, d["os"], d["ss"], B["fe"], d["T"], d["T2"], d["poles"], B["de"], B["x"]))
    got = {}
    with ProcessPoolExecutor(int(os.environ.get("NI_WORKERS", "10"))) as ex:
        for name, c, out in ex.map(NF.work, tasks):
            got.setdefault(name, {})[c] = out
    res = {"label": "probe; exploratory; " + label, "configurations": {}}
    for ci, (name, reg, vs, wt, ref, _, _) in enumerate(conf):
        cells = got[name]
        rv = {v: {"cells": {str(c): cells[c][v][0] for c in cells}} for v in vs}
        excl = sorted({str(c) for v in vs for c in cells if cells[c][v][0]["at_bound"] or not np.isfinite(cells[c][v][0]["err_delta1e4"])
                       or not np.isfinite(cells[c][v][0]["err_s"])}, key=int)
        for v in vs:
            rc = rv[v]["cells"]
            use = [k for k in rc if k not in excl]
            rv[v].update({"sum_fixed_chi2": float(sum(rc[k]["fixed_chi2"] for k in rc)), "sum_fixed_ndf": int(sum(rc[k]["fixed_ndf"] for k in rc)),
                          "sum_fixed_chi2_cells_used": float(sum(rc[k]["fixed_chi2"] for k in use)),
                          "combined_delta1e4": HF.combine([rc[k]["delta1e4"] for k in use], [rc[k]["err_delta1e4"] for k in use]),
                          "combined_s": HF.combine([rc[k]["s"] for k in use], [rc[k]["err_s"] for k in use])})
        res["configurations"][name] = {"index": ci, "region": reg, "weight_pt": wt, "reference": ref, "excluded_cells": excl, "variants": rv}
    res["wall_s"] = time.time() - t0
    print("%s: %d cell fits, %.0f s" % (label, len(tasks), time.time() - t0), flush=True)
    return res


def compare(a, b):
    """largest |difference| of delta, s, err, chi2 over every configuration, variant, cell and the combined values"""
    mx = {"delta": 0.0, "s": 0.0, "err_delta": 0.0, "err_s": 0.0, "fixed_chi2": 0.0, "comb_delta": 0.0, "comb_s": 0.0, "comb_err_delta": 0.0, "comb_err_s": 0.0}
    nitems = 0
    for n, ca in a["configurations"].items():
        cb = b["configurations"][n]
        if ca["excluded_cells"] != cb["excluded_cells"]:
            mx.setdefault("excluded_cells_differ", {})[n] = [ca["excluded_cells"], cb["excluded_cells"]]
        for v, va in ca["variants"].items():
            vb = cb["variants"][v]
            for k, x in va["cells"].items():
                y = vb["cells"][k]
                for key, nm in (("delta1e4", "delta"), ("s", "s"), ("err_delta1e4", "err_delta"), ("err_s", "err_s"), ("fixed_chi2", "fixed_chi2")):
                    d = abs(x[key] - y[key])
                    d = 0.0 if (not np.isfinite(x[key]) and not np.isfinite(y[key])) else d
                    mx[nm] = max(mx[nm], float(d))
                    nitems += 1
            for key, nm, f in (("combined_delta1e4", "comb_delta", "mean"), ("combined_s", "comb_s", "mean"), ("combined_delta1e4", "comb_err_delta", "err"), ("combined_s", "comb_err_s", "err")):
                mx[nm] = max(mx[nm], float(abs(va[key][f] - vb[key][f])))
                nitems += 1
    mx["items_compared"] = nitems
    return mx


def main():
    t0 = time.time()
    D0 = dict(np.load(os.path.join(PROBES, "2026-12-04_network_interpolation", "ni_data.npz")))
    G0 = dict(np.load(os.path.join(INTERP, "gi_data.npz")))
    EN = dict(np.load(os.path.join(HERE, "ev_hist_ni.npz")))
    EG = dict(np.load(os.path.join(HERE, "ev_hist_gi.npz")))
    need = ["Jpsi", "psi2S", "Y1S", "Y2S", "Y3S", "Z"]
    M = {l: GF.load_model(l) for l in need}
    # (ii) opposite sign of M u X, same-sign arrays as stored
    D2, G2 = dict(D0), dict(G0)
    for reg in ("Jpsi", "psi2S"):
        D2[reg + "_os"] = EN[reg + "_os"]
    for reg in ("Ups", "Z"):
        for ver in ("all", "glob"):
            G2["%s_os_%s" % (reg, ver)] = EG["%s_os_%s" % (reg, ver)]
    # (iii) the same-sign arrays too (same flavour, all or glob, as the configuration uses)
    D3, G3 = dict(D2), dict(G2)
    for reg in ("Jpsi", "psi2S"):
        D3[reg + "_ss_all"] = EN[reg + "_ss_all"]
    for reg in ("Ups", "Z"):
        for ver in ("all", "glob"):
            G3["%s_ss_%s" % (reg, ver)] = EG["%s_ss_%s" % (reg, ver)]
    out = {"label": "probe; exploratory", "tag": "_p1", "runs": {}}
    out["runs"]["i_stored"] = run(D0, G0, M, "(i) stored histograms")
    out["runs"]["ii_os_MuX"] = run(D2, G2, M, "(ii) opposite sign of M u X, same sign as stored")
    out["runs"]["iii_os_ss_MuX"] = run(D3, G3, M, "(iii) opposite and same sign of M u X")
    stored = json.load(open(os.path.join(INTERP, "gi_fit_results_p1.json"), encoding="utf-8"))
    out["KE4_i_against_gi_fit_results_p1"] = compare(out["runs"]["i_stored"], stored)
    out["KE4_i_against_gi_fit_results_p1"]["pass"] = bool(all(v == 0.0 for k, v in out["KE4_i_against_gi_fit_results_p1"].items() if k not in ("items_compared", "excluded_cells_differ")) and "excluded_cells_differ" not in out["KE4_i_against_gi_fit_results_p1"])
    print("KE4:", json.dumps(out["KE4_i_against_gi_fit_results_p1"]), flush=True)
    out["largest_change_vs_i"] = {"ii": compare(out["runs"]["ii_os_MuX"], out["runs"]["i_stored"]), "iii": compare(out["runs"]["iii_os_ss_MuX"], out["runs"]["i_stored"])}
    out["wall_s"] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, "ev_fit_results.json"), "w", encoding="utf-8"), indent=1, default=float)
    print("done %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
