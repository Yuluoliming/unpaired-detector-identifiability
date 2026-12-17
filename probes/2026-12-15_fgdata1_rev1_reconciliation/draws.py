# -*- coding: utf-8 -*-
"""Why the posterior term of psi(2S) cell 7 (delta) is 0.33 in FGDATA1 and 0.70 in REV1: the 20 + 20 draws, fit by fit.

FGDATA1 stored only the s.d. of its draws; its templates are still in the probe cache, so its 60 held-out fits per draw
are repeated here with the unchanged ni_fit (CPU).  Check that this is the same calculation: the s.d. recomputed here must
equal the 32 posterior terms stored in studies/FGDATA1/S9_verdict.json (line 1e-6 relative).
Writes draws.json next to this script; reads both study folders, writes nothing there.
usage: CUDA_VISIBLE_DEVICES=-1 python -B draws.py
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
GT = os.path.join(ROOT, "probes", "2026-12-09_global_track_rule")
CACHE = "D:/otus_program_data/probe_cache/global_track_rule_2026-12-09"
sys.path.insert(0, os.path.join(GT, "interp"))
sys.stdout.reconfigure(encoding="utf-8")
import gi_fit as GF  # noqa: E402

NF, HF = GF.NF, GF.HF
PSI, UPS = "psi2S|rule, SS all", "Ups|glob, SS all|weighted, reference N"
JUDGED = {PSI: [2, 3, 7, 8, 12, 13], UPS: [2, 3, 7, 8, 12, 13, 17, 18]}
load = lambda *p: json.load(open(os.path.join(ROOT, *p), encoding="utf-8"))


def model(line, key):
    z = np.load(os.path.join(CACHE, "gi_%s_fgdata1_%s.npz" % (line, key)))
    return {"cells": [int(c) for c in z["cells"]], "h": {str(v): z[str(v)] for v in z["variants"]}}


def main():
    D, G = dict(np.load(os.path.join(GF.NI_DIR, "ni_data.npz"))), dict(np.load(os.path.join(GF.HERE, "gi_data.npz")))
    tasks = []
    keys = ["draw%02d" % i for i in range(20)]
    for key in keys:
        M = {l: model(l, key) for l in ("Y1S", "Y2S", "Y3S", "psi2S")}
        for name, reg, wt, ref, o, s in ((PSI, "psi2S", False, None, D["psi2S_os"], D["psi2S_ss_all"]), (UPS, "Ups", True, "N", G["Ups_os_glob"], G["Ups_ss_all"])):
            bd = NF.build(reg, ["N"], wt, ref, o, s, M)
            tasks += [(key + "||" + name, c, d["os"], d["ss"], bd["fe"], d["T"], d["T2"], d["poles"], bd["de"], bd["x"]) for c, d in bd["cells"].items()]
    fa = {}
    with ProcessPoolExecutor(6) as ex:
        for name, c, out in ex.map(NF.work, tasks):
            k, conf = name.split("||")
            fa.setdefault(k, {}).setdefault(conf, {})[int(c)] = out["N"][0]
    g4 = load("studies", "FGDATA1-REV1", "S9_g4.json")
    fb = {k: {conf: {int(c): v for c, v in g4["fits"][k][conf].items()} for conf in (PSI, UPS)} for k in keys}
    stored = {(t["configuration"], t["label"], t["quantity"]): t for t in load("studies", "FGDATA1", "S9_verdict.json")["tests"]}
    out, worst = {"readings": []}, 0.0
    for conf in (PSI, UPS):
        for cells, label in [([c], "cell %d" % c) for c in sorted(fa[keys[0]][conf])] + [(JUDGED[conf], "combined, judged cells")]:
            for q, e, n in (("delta1e4", "err_delta1e4", "delta"), ("s", "err_s", "s")):
                get = lambda f: [f[k][conf][cells[0]][q] if len(cells) == 1 else HF.combine([f[k][conf][c][q] for c in cells], [f[k][conf][c][e] for c in cells])["mean"] for k in keys]
                a, b = np.array(get(fa), float), np.array(get(fb), float)
                r = {"reading": "%s %s %s" % (conf.split("|")[0], label, n), "FGDATA1": a.tolist(), "REV1": b.tolist(), "sd": [float(a.std(ddof=1)), float(b.std(ddof=1))],
                     "half_width_of_the_central_68_percent": [float(np.subtract(*np.percentile(v, [84.135, 15.865])) / 2) for v in (a, b)],
                     "at_bound": [int(sum(any(f[k][conf][c]["at_bound"] for c in cells) for k in keys)) for f in (fa, fb)]}
                t = stored.get((conf, label, n))
                if t is not None:
                    r["judged"] = True
                    worst = max(worst, abs(r["sd"][0] / t["posterior"] - 1.0))
                out["readings"].append(r)
    out["known_answer"] = {"largest_relative_difference_to_the_32_stored_posterior_terms": worst, "line": 1e-6, "pass": bool(worst <= 1e-6)}
    json.dump(out, open(os.path.join(HERE, "draws.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(out["known_answer"]))
    for r in out["readings"]:
        print("%-36s sd %8.4f %8.4f | 68%% %8.4f %8.4f | at bound %2d %2d" % (r["reading"], *r["sd"], *r["half_width_of_the_central_68_percent"], *r["at_bound"]))
    for r in out["readings"]:
        if r["reading"] == "psi2S cell 7 delta":
            print("FGDATA1", np.round(np.sort(r["FGDATA1"]), 2).tolist())
            print("REV1   ", np.round(np.sort(r["REV1"]), 2).tolist())


if __name__ == "__main__":
    main()
