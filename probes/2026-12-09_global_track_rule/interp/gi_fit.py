# -*- coding: utf-8 -*-
"""Fits of the interpolation under the rule "both muons have a global track" for the Upsilon and Z regions (probe; CPU).

Label: probe; exploratory numbers, not results.  Variant of probes/2026-12-04_network_interpolation/ni_fit.py: build(), work()
are imported from it unchanged (which in turn use ho_fit.fit_fixed / closure / combine of 2026-12-03), and so is the loading of
the 12-04 charmonium templates.  Only the configurations, the data arrays and the template source are new.

Environment
  GI_FIT_MODE  old | new      (default new)
      old   templates of 12-04 (ni_<line>.npz, model N) with the "all" data of gi_data.npz and the charmonium data of 12-04:
            known answer KA2 against ni_fit_results.json (combined delta within 0.02 [1e-4], combined s within 2e-4,
            J/psi, psi(2S), Upsilon weighted, Z).  Output gi_fit_results_ka2.json
      new   Z and Upsilon templates from gi_model.py (gi_<line><GI_TAG>.npz in the global_track_rule cache), charmonium
            templates REBUILT by gi_model.py (same tag; variants V1p N N_alt N_nopass), "rule, SS all" only.  Output gi_fit_results<GI_TAG>.json
  GI_TAG       tag of the template files of gi_model.py (default _gi)
  GI_SMOKE     1: reads the *_smoke template files (gi_model.py smoke runs)
  NI_WORKERS   processes (default 10)
Data configurations of the Upsilon and Z regions
  "all"            12-04 data (no track requirement)
  "glob"           opposite and same sign both restricted to pairs with both muons having a global track     <- the one to read
  "glob, SS all"   opposite sign restricted, the same-sign template not restricted (control)
Charmonium: only "rule, SS all" (12-04 data), templates of 12-04 in old mode, rebuilt (same tag) in new mode.
Upsilon pair-pT weights follow ni_fit: reference variant named in the configuration ("ref N", "ref V1p", "ref V1") or none.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GT = os.path.dirname(HERE)
PROBES = os.path.dirname(GT)
NI_DIR = os.path.join(PROBES, "2026-12-04_network_interpolation")
sys.path.insert(0, NI_DIR)
import ni_fit as NF  # noqa: E402   (imports ho_common, ho_fit; build, work, ss_ratio are used unchanged)

H, HF = NF.H, NF.HF
OLD = os.environ.get("GI_FIT_MODE", "new") == "old"
TAG = os.environ.get("GI_TAG", "_gi")
SM = "_smoke" if os.environ.get("GI_SMOKE", "") == "1" else ""
NEWCACHE = "D:/otus_program_data/probe_cache/global_track_rule_2026-12-09"
LINES = NF.LINES


def load_model(line):
    if OLD:
        z = np.load(os.path.join(NF.CACHE, "ni_%s.npz" % line))
    else:
        z = np.load(os.path.join(NEWCACHE, "gi_%s%s%s.npz" % (line, TAG, SM)))
    return {"cells": [int(c) for c in z["cells"]], "h": {str(v): z[str(v)] for v in z["variants"]}}


def main():
    t0 = time.time()
    D = dict(np.load(os.path.join(NI_DIR, "ni_data.npz")))
    G = dict(np.load(os.path.join(HERE, "gi_data.npz")))
    need = ["Jpsi", "psi2S"] + (["Y1S", "Y2S", "Y3S", "Z"])
    M = {l: load_model(l) for l in need}
    have = lambda vs, reg: [v for v in vs if all(v in M[l]["h"] for l in LINES[reg])]
    dsel = lambda reg, name: {"all": (G[reg + "_os_all"], G[reg + "_ss_all"]), "glob": (G[reg + "_os_glob"], G[reg + "_ss_glob"]),
                              "glob, SS all": (G[reg + "_os_glob"], G[reg + "_ss_all"])}[name]
    conf = []                       # (name, region, variants, weight_pt, ref, osd, ssd)
    for reg in ("Jpsi", "psi2S"):
        vs = NF.CHARM
        conf.append((reg + "|rule, SS all", reg, have(vs, reg), False, None, D[reg + "_os"], D[reg + "_ss_all"]))
    if OLD:
        o, s = dsel("Z", "all")
        conf.append(("Z|all", "Z", have(NF.NET, "Z"), False, None, o, s))
        o, s = dsel("Ups", "all")
        conf.append(("Ups|all|weighted, reference N", "Ups", have(NF.NET, "Ups"), True, "N", o, s))
    else:
        for dn in ("glob", "glob, SS all", "all"):
            o, s = dsel("Z", dn)
            conf.append(("Z|" + dn, "Z", have(["V0", "V1", "V1p", "N", "Nnp"], "Z"), False, None, o, s))
            o, s = dsel("Ups", dn)
            conf.append(("Ups|%s|weighted, reference N" % dn, "Ups", have(["N", "Nnp"], "Ups"), True, "N", o, s))
            conf.append(("Ups|%s|weighted, reference V1p" % dn, "Ups", have(["V1p"], "Ups"), True, "V1p", o, s))
            conf.append(("Ups|%s|weighted, reference V1" % dn, "Ups", have(["V0", "V1"], "Ups"), True, "V1", o, s))
            conf.append(("Ups|%s|no weight" % dn, "Ups", have(["V1p", "V1", "N", "Nnp"], "Ups"), False, None, o, s))
    tasks, meta = [], {}
    for name, reg, vs, wt, ref, osd, ssd in conf:
        B = NF.build(reg, vs, wt, ref, osd, ssd, M)
        meta[name] = {"region": reg, "variants": vs, "weight_pt": wt, "reference": ref, "os": {c: B["cells"][c]["os"] for c in B["cells"]},
                      "ss": {c: B["cells"][c]["ss"] for c in B["cells"]}, "fw": {str(c): B["cells"][c]["fw"] for c in B["cells"]}}
        for c, d in B["cells"].items():
            tasks.append((name, c, d["os"], d["ss"], B["fe"], d["T"], d["T2"], d["poles"], B["de"], B["x"]))
    print("%d cell fits in %d configurations (mode %s)" % (len(tasks), len(conf), "old" if OLD else "new"), flush=True)
    got = {}
    with ProcessPoolExecutor(int(os.environ.get("NI_WORKERS", "10"))) as ex:
        for name, c, out in ex.map(NF.work, tasks):
            got.setdefault(name, {})[c] = out
    res, curves = {"label": "probe; exploratory", "mode": "old" if OLD else "new", "tag": TAG, "configurations": {}}, {}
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
            cd, cs = rv[v]["combined_delta1e4"], rv[v]["combined_s"]
            print("%-40s %-6s excl %-10s delta %+6.2f +- %.2f (chi2 %5.1f/%d)  s %.4f +- %.4f (chi2 %5.1f/%d)  fixed chi2 %7.1f/%d"
                  % (name, v, ",".join(excl) or "-", cd["mean"], cd["err"], cd["chi2"], cd["ndf"], cs["mean"], cs["err"], cs["chi2"], cs["ndf"],
                     rv[v]["sum_fixed_chi2"], rv[v]["sum_fixed_ndf"]), flush=True)
            for c in cells:
                for k, a in cells[c][v][1].items():
                    curves["%d|%s|%d|%s" % (ci, v, c, k)] = a
        for c in cells:
            curves["%d|os|%d" % (ci, c)], curves["%d|ss|%d" % (ci, c)] = meta[name]["os"][c], meta[name]["ss"][c]
        res["configurations"][name] = {"index": ci, "region": reg, "weight_pt": wt, "reference": ref, "excluded_cells": excl, "variants": rv, "fw": meta[name]["fw"]}
    if OLD:
        old = json.load(open(os.path.join(NI_DIR, "ni_fit_results.json")))["configurations"]
        pairs = (("Jpsi|rule, SS all", "Jpsi|rule, SS all"), ("psi2S|rule, SS all", "psi2S|rule, SS all"),
                 ("Ups|all|weighted, reference N", "Ups|weighted"), ("Z|all", "Z"))
        ka, ok = {}, True
        for new_name, old_name in pairs:
            a, b = res["configurations"][new_name]["variants"]["N"], old[old_name]["variants"]["N"]
            dd = abs(a["combined_delta1e4"]["mean"] - b["combined_delta1e4"]["mean"])
            ds = abs(a["combined_s"]["mean"] - b["combined_s"]["mean"])
            r = {"delta1e4_now": a["combined_delta1e4"]["mean"], "delta1e4_12-04": b["combined_delta1e4"]["mean"], "abs_diff_delta": dd,
                 "s_now": a["combined_s"]["mean"], "s_12-04": b["combined_s"]["mean"], "abs_diff_s": ds,
                 "excluded_now": res["configurations"][new_name]["excluded_cells"], "excluded_12-04": old[old_name]["excluded_cells"],
                 "pass": bool(dd < 0.02 and ds < 2e-4)}
            ok = ok and r["pass"]
            ka[old_name] = r
        res["known_answers"] = {"KA2": dict(ka, **{"pass": bool(ok)})}
        print("KA2: " + json.dumps(res["known_answers"]["KA2"], default=float))
    res["wall_s"] = time.time() - t0
    stem = "gi_fit_results_ka2" if OLD else "gi_fit_results%s%s" % (TAG, SM)
    json.dump(res, open(os.path.join(HERE, stem + ".json"), "w", encoding="utf-8"), indent=1, default=float)
    np.savez_compressed(os.path.join(HERE, stem.replace("results", "curves") + ".npz"), **curves)
    print("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
