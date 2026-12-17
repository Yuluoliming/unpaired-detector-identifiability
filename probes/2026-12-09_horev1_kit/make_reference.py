# -*- coding: utf-8 -*-
"""Runs the EXISTING code (ni_fit.build, ho_fit.fit_fixed / closure / combine; read only, imported) on the 13 HOREV1
configurations and writes the reference in the output schema of SPEC.md: reference_results.json, reference_curves.npz
(into this folder).  Also checks the numbers against the two stored legacy results (gi_fit_results_ka2.json,
gi_fit_results_dataonly.json): every shared quantity must be identical.
usage: CUDA_VISIBLE_DEVICES=-1 python -B make_reference.py        (4 processes)
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import horev1_configs as C  # noqa: E402

sys.path.insert(0, C.NI_DIR)
import ni_fit as NF  # noqa: E402

HF, H = NF.HF, NF.H


def work2(task):
    cid, c, os_, ss, fe, T, T2, poles, de, x = task
    out = {}
    for v in T:
        L = T[v].shape[0]
        f0 = HF.fit_fixed(os_, ss, fe, T[v], T2[v], poles, de, x)
        cl = HF.closure(os_, ss, fe, T[v], T2[v], poles, de, x)
        d, s = cl["delta1e4"] * 1e-4, cl["s"]
        fb = HF.fit_fixed(os_, ss, fe, T[v], T2[v], poles, de, x, d, s)       # variance re-frozen at the best point (as the last pass of closure)
        tm = np.vstack([HF.morph(fe, T[v][l], poles[l], d, s, de) for l in range(L)])
        pb, _ = HF.solve(os_, ss, tm, fb["var"], x)
        ndf = int(os_.size - (L + 2))
        rec = {"n_data": float(os_.sum()), "fixed_chi2": f0["chi2"], "fixed_ndf": ndf,
               "fixed_yields": [float(a) for a in f0["p"][:L]], "fixed_k0": float(f0["p"][L]), "fixed_k1": float(f0["p"][L + 1]),
               "delta1e4": cl["delta1e4"], "s": cl["s"], "chi2": cl["chi2"], "closure_ndf": ndf - 2, "at_bound": cl["at_bound"],
               "err_delta1e4": cl["err_delta1e4"], "err_s": cl["err_s"], "err_delta_cross": cl["err_delta_cross"], "err_s_cross": cl["err_s_cross"],
               "hess_err": cl.get("hess_err"),
               "closure_yields": [float(a) for a in pb[:L]], "closure_k0": float(pb[L]), "closure_k1": float(pb[L + 1])}
        cur = {"mu": f0["mu"], "bkg": f0["bkg"], "var": f0["var"], "lines": np.array([f0["p"][l] * f0["tm"][l] for l in range(L)])}
        out[v] = (rec, cur)
    return cid, c, out


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def main():
    t0 = time.time()
    files = {"ni": np.load(os.path.join(C.PAYLOAD, "inputs", "ni_data.npz")), "gi": np.load(os.path.join(C.PAYLOAD, "inputs", "gi_data.npz"))}
    # the models: read from the payload copies (same bytes as the cache)
    def load_model(line):
        z = np.load(os.path.join(C.PAYLOAD, "inputs", "templates_%s.npz" % line))
        return {"cells": [int(c) for c in z["cells"]], "h": {str(v): z[str(v)] for v in z["variants"]}}
    M = {l: load_model(l) for l in ("Jpsi", "psi2S", "Y1S", "Y2S", "Y3S", "Z")}
    tasks, built = [], {}
    for cid, name, reg, (fk, ok, sk), wt, ref, vs, legacy, lf in C.CONFIGS:
        B = NF.build(reg, vs, wt, ref, files[fk][ok], files[fk][sk], M)
        built[cid] = B
        for c, d in B["cells"].items():
            tasks.append((cid, c, d["os"], d["ss"], B["fe"], d["T"], d["T2"], d["poles"], B["de"], B["x"]))
    print("%d cell tasks" % len(tasks), flush=True)
    got = {}
    with ProcessPoolExecutor(4) as ex:
        for cid, c, out in ex.map(work2, tasks):
            got.setdefault(cid, {})[c] = out
    res, curves = {"task": "HOREV1", "implementation": "existing code (ni_fit / ho_fit), wrapped by make_reference.py", "configurations": {}}, {}
    for cid, name, reg, (fk, ok, sk), wt, ref, vs, legacy, lf in C.CONFIGS:
        cells, B = got[cid], built[cid]
        excl = sorted({str(c) for v in vs for c in cells if cells[c][v][0]["at_bound"] or not np.isfinite(cells[c][v][0]["err_delta1e4"]) or not np.isfinite(cells[c][v][0]["err_s"])}, key=int)
        rv = {}
        for v in vs:
            rc = {str(c): cells[c][v][0] for c in cells}
            use = [k for k in rc if k not in excl]
            rv[v] = {"cells": rc, "sum_fixed_chi2": float(sum(rc[k]["fixed_chi2"] for k in rc)), "sum_fixed_ndf": int(sum(rc[k]["fixed_ndf"] for k in rc)),
                     "sum_fixed_chi2_cells_used": float(sum(rc[k]["fixed_chi2"] for k in use)), "sum_fixed_ndf_cells_used": int(sum(rc[k]["fixed_ndf"] for k in use)),
                     "combined_delta1e4": HF.combine([rc[k]["delta1e4"] for k in use], [rc[k]["err_delta1e4"] for k in use]),
                     "combined_s": HF.combine([rc[k]["s"] for k in use], [rc[k]["err_s"] for k in use])}
            for c in cells:
                for k, a in cells[c][v][1].items():
                    curves["%s|%s|%d|%s" % (cid, v, c, k)] = a
        for c in cells:
            curves["%s|os|%d" % (cid, c)], curves["%s|ss|%d" % (cid, c)] = B["cells"][c]["os"], B["cells"][c]["ss"]
        res["configurations"][cid] = {"name": name, "region": reg, "lines": B["lines"], "cells": [int(c) for c in cells], "weight_pt": wt, "weight_reference": ref,
                                      "variants_order": vs, "excluded_cells": excl,
                                      "pt_weights": ({str(c): B["cells"][c]["fw"] for c in cells} if wt else None), "variants": rv}
    # ---- agreement with the stored legacy results
    legacy_all = {k: json.load(open(p, encoding="utf-8")) for k, p in C.LEGACY_FILES.items()}
    worst, nchk = 0.0, 0
    flags_ok = True
    for cid, name, reg, src, wt, ref, vs, lname, lf in C.CONFIGS:
        L = legacy_all[lf]["configurations"][lname]
        flags_ok &= (L["excluded_cells"] == res["configurations"][cid]["excluded_cells"])
        for v in L["variants"]:
            for k, rec in L["variants"][v]["cells"].items():
                new = res["configurations"][cid]["variants"][v]["cells"][k]
                for q in rec:
                    if q in ("hess_err",) or not isinstance(rec[q], (int, float)) or isinstance(rec[q], bool):
                        continue
                    a, b = rec[q], new[q]
                    if a is None or b is None or not (np.isfinite(a) and np.isfinite(b)):
                        flags_ok &= (not np.isfinite(a if a is not None else np.nan)) == (not np.isfinite(b if b is not None else np.nan))
                        continue
                    worst, nchk = max(worst, abs(a - b)), nchk + 1
    res["check_against_stored_results"] = {"largest_abs_difference": worst, "quantities_compared": nchk, "excluded_cells_and_nan_pattern_identical": bool(flags_ok)}
    res["wall_s"] = time.time() - t0
    json.dump(clean(res), open(os.path.join(HERE, "reference_results.json"), "w", encoding="utf-8"), indent=1)
    np.savez_compressed(os.path.join(HERE, "reference_curves.npz"), **curves)
    print(json.dumps(res["check_against_stored_results"]), "wall %.0f s" % res["wall_s"])


if __name__ == "__main__":
    main()
