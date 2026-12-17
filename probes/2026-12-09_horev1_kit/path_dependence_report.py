# -*- coding: utf-8 -*-
"""Splits path_dependence.json into clean cells and flagged cells (flag definition of compare.clean_cells) and lists the worst cells."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import compare as CP
ref = json.load(open(os.path.join(HERE, "reference_results.json")))
pd = json.load(open(os.path.join(HERE, "path_dependence.json")))
flag = {cid: CP.clean_cells(c) for cid, c in ref["configurations"].items()}
fin = lambda a: a is not None and np.isfinite(a)
out = {}
for e in ("E1", "E2", "E3", "E4", "E5"):
    for cls in ("clean", "flagged"):
        dd, ds, ch, er, worst = [], [], [], [], []
        for r in pd["rows"]:
            isflag = str(r["cell"]) in flag[r["config"]]
            if (cls == "flagged") != isflag: continue
            x, b = r["exps"][e], r["exps"]["E0"]
            if not (fin(b["err_delta1e4"]) and fin(b["err_s"])): continue
            a1, a2 = abs(x["delta1e4"] - b["delta1e4"]) / b["err_delta1e4"], abs(x["s"] - b["s"]) / b["err_s"]
            dd.append(a1); ds.append(a2); ch.append(abs(x["chi2"] - b["chi2"]))
            if fin(x["err_delta1e4"]) and fin(x["err_s"]): er.append(max(abs(x["err_delta1e4"] - b["err_delta1e4"]) / b["err_delta1e4"], abs(x["err_s"] - b["err_s"]) / b["err_s"]))
            worst.append((max(a1, a2), r["config"], r["variant"], r["cell"]))
        worst.sort(reverse=True)
        out["%s|%s" % (e, cls)] = {"n": len(dd), "max_delta_in_errors": max(dd) if dd else None, "max_s_in_errors": max(ds) if ds else None, "max_chi2_abs": max(ch) if ch else None,
                                  "max_err_rel": max(er) if er else None, "worst3": worst[:3]}
for k, v in out.items(): print(k, json.dumps(v, default=float))
json.dump(out, open(os.path.join(HERE, "path_dependence_split.json"), "w"), indent=1, default=float)
