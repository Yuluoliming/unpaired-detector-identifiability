# -*- coding: utf-8 -*-
"""The stretch function on the held-out resonances: the fits (probe; CPU).

Label: probe; my check (Fable), no second implementation.  Sandbox numbers, not results.
The spectrum of each region is fitted exactly as in the interpolation of 2026-12-04 (ni_fit.build and ni_fit.work,
i.e. ho_fit.fit_fixed, closure and combine, imported and used unchanged):
    OS_i = sum_l N_l T_l,i + (k0 + k1 x_i) SS_i ;   closure: every template shifted by delta and stretched by s.
delta = 0 and s = 1 mean that the prediction is right.  New here: the templates (sf_heldout_model.py).
Data: the charmonium under the rule with ALL same-sign pairs as background template (the configuration read on
2026-12-04); Z and Upsilon as stored on 2026-12-03.  Upsilon: three lines fitted together, pair-pT weights per cell
and line from the variant S (for K: from K itself, as V1 was fitted).
Known answer KH2 (gates): K / Kp give the per-cell delta and s stored for V1 / V1p in ni_fit_results.json to 1e-6.
Predictions: PREDICTIONS.md (PH1 to PH6).
usage: python -B sf_heldout_fit.py -> sf_heldout_fit.json, sf_heldout_curves.npz      (SF_WORKERS: processes, default 10)
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
NIDIR = os.path.join(PROBES, "2026-12-04_network_interpolation")
sys.path.insert(0, NIDIR)
sys.stdout.reconfigure(encoding="utf-8")
import ni_fit as NF  # noqa: E402

HF, HO = NF.HF, NF.HO
CACHE = "D:/otus_program_data/probe_cache/stretch_function_2026-12-04"
LINES = NF.LINES


def load_model(line):
    z = np.load(os.path.join(CACHE, "sf_%s.npz" % line))
    return {"cells": [int(c) for c in z["cells"]], "h": {str(v): z[str(v)] for v in z["variants"]}}


def main():
    t0 = time.time()
    D = dict(np.load(os.path.join(NIDIR, "ni_data.npz")))
    D0 = dict(np.load(os.path.join(HO, "ho_data.npz")))
    M = {l: load_model(l) for ls in LINES.values() for l in ls}
    pts = [v for v in M["psi2S"]["h"] if v not in ("K", "Kp")]
    conf = [("Jpsi|rule, SS all", "Jpsi", ["Kp"] + pts, False, None, D["Jpsi_os"], D["Jpsi_ss_all"]),
            ("psi2S|rule, SS all", "psi2S", ["Kp"] + pts, False, None, D["psi2S_os"], D["psi2S_ss_all"]),
            ("Z", "Z", ["K"] + pts, False, None, D0["Z_os"], D0["Z_ss"]),
            ("Ups|weighted, reference K", "Ups", ["K"], True, "K", D0["Ups_os"], D0["Ups_ss"]),
            ("Ups|weighted", "Ups", pts, True, "S", D0["Ups_os"], D0["Ups_ss"])]
    tasks, meta = [], {}
    for name, reg, vs, wt, ref, osd, ssd in conf:
        B = NF.build(reg, vs, wt, ref, osd, ssd, M)
        meta[name] = {"os": {c: B["cells"][c]["os"] for c in B["cells"]}, "ss": {c: B["cells"][c]["ss"] for c in B["cells"]}, "centres": B["centres"]}
        for c, d in B["cells"].items():
            tasks.append((name, c, d["os"], d["ss"], B["fe"], d["T"], d["T2"], d["poles"], B["de"], B["x"]))
    print("%d cell fits in %d configurations; points %s" % (len(tasks), len(conf), pts), flush=True)
    got = {}
    with ProcessPoolExecutor(int(os.environ.get("SF_WORKERS", "10"))) as ex:
        for name, c, out in ex.map(NF.work, tasks):
            got.setdefault(name, {})[c] = out
    res, curves = {"configurations": {}}, {}
    old = json.load(open(os.path.join(NIDIR, "ni_fit_results.json"), encoding="utf-8"))["configurations"]
    oldname = {"Ups|weighted, reference K": "Ups|weighted, reference V1"}
    for ci, (name, reg, vs, wt, ref, _, _) in enumerate(conf):
        cells = got[name]
        rv = {v: {"cells": {str(c): cells[c][v][0] for c in cells}} for v in vs}
        excl = sorted({str(c) for v in vs for c in cells if cells[c][v][0]["at_bound"] or not np.isfinite(cells[c][v][0]["err_delta1e4"])
                       or not np.isfinite(cells[c][v][0]["err_s"])}, key=int)
        # the same rule on 2026-12-04 excluded a cell when it ran away in any of THAT fit's variants; the union of both
        # lists makes the combined numbers comparable with the ones recorded then (added after the first run, which
        # showed that psi(2S) cell 18, s = 1.5 +- 0.07, is kept by the rule here and was excluded there)
        excl2 = sorted(set(excl) | {str(c) for c in old.get(oldname.get(name, name), {}).get("excluded_cells", [])}, key=int)
        for v in vs:
            rc = rv[v]["cells"]
            use = [k for k in rc if k not in excl]
            rv[v].update({"sum_fixed_chi2": float(sum(rc[k]["fixed_chi2"] for k in rc)), "sum_fixed_ndf": int(sum(rc[k]["fixed_ndf"] for k in rc)),
                          "combined_delta1e4": HF.combine([rc[k]["delta1e4"] for k in use], [rc[k]["err_delta1e4"] for k in use]),
                          "combined_s": HF.combine([rc[k]["s"] for k in use], [rc[k]["err_s"] for k in use])})
            cd, cs = rv[v]["combined_delta1e4"], rv[v]["combined_s"]
            print("%-26s %-4s excl %-8s delta %+6.2f +- %.2f (chi2 %5.1f/%d)  s %.4f +- %.4f (chi2 %5.1f/%d)  fixed chi2 %7.1f/%d"
                  % (name, v, ",".join(excl) or "-", cd["mean"], cd["err"], cd["chi2"], cd["ndf"], cs["mean"], cs["err"], cs["chi2"], cs["ndf"],
                     rv[v]["sum_fixed_chi2"], rv[v]["sum_fixed_ndf"]), flush=True)
            if excl2 != excl:
                use2 = [k for k in rc if k not in excl2]
                rv[v]["with_the_cells_excluded_on_2026-12-04_too"] = {
                    "excluded": excl2, "combined_delta1e4": HF.combine([rc[k]["delta1e4"] for k in use2], [rc[k]["err_delta1e4"] for k in use2]),
                    "combined_s": HF.combine([rc[k]["s"] for k in use2], [rc[k]["err_s"] for k in use2]),
                    "sum_fixed_chi2": float(sum(rc[k]["fixed_chi2"] for k in use2)), "sum_fixed_ndf": int(sum(rc[k]["fixed_ndf"] for k in use2))}
                c2 = rv[v]["with_the_cells_excluded_on_2026-12-04_too"]
                print("%-26s %-4s excl %-8s delta %+6.2f +- %.2f (chi2 %5.1f/%d)  s %.4f +- %.4f (chi2 %5.1f/%d)  fixed chi2 of these cells %7.1f/%d"
                      % ("", v, ",".join(excl2), c2["combined_delta1e4"]["mean"], c2["combined_delta1e4"]["err"], c2["combined_delta1e4"]["chi2"], c2["combined_delta1e4"]["ndf"],
                         c2["combined_s"]["mean"], c2["combined_s"]["err"], c2["combined_s"]["chi2"], c2["combined_s"]["ndf"], c2["sum_fixed_chi2"], c2["sum_fixed_ndf"]), flush=True)
            for c in cells:
                for k, a in cells[c][v][1].items():
                    curves["%d|%s|%d|%s" % (ci, v, c, k)] = a
        for c in cells:
            curves["%d|os|%d" % (ci, c)], curves["%d|ss|%d" % (ci, c)] = meta[name]["os"][c], meta[name]["ss"][c]
        curves["%d|centres" % ci] = meta[name]["centres"]
        res["configurations"][name] = {"index": ci, "region": reg, "weight_pt": wt, "reference": ref, "excluded_cells": excl, "variants": rv}
    # ---- KH2
    worst, kh = [0.0, 0.0], {}
    for mine, v_mine, theirs, v_old in (("Jpsi|rule, SS all", "Kp", "Jpsi|rule, SS all", "V1p"), ("psi2S|rule, SS all", "Kp", "psi2S|rule, SS all", "V1p"),
                                        ("Z", "K", "Z", "V1"), ("Ups|weighted, reference K", "K", "Ups|weighted, reference V1", "V1")):
        a, b = res["configurations"][mine]["variants"][v_mine]["cells"], old[theirs]["variants"][v_old]["cells"]
        dd = max(abs(a[k]["delta1e4"] - b[k]["delta1e4"]) for k in a)
        ds = max(abs(a[k]["s"] - b[k]["s"]) for k in a)
        kh[mine] = {"largest_difference_delta1e4": dd, "largest_difference_s": ds}
        worst = [max(worst[0], dd), max(worst[1], ds)]
    res["KH2"] = {"by_configuration": kh, "pass": bool(worst[0] < 1e-6 and worst[1] < 1e-6)}
    print("KH2: " + json.dumps(res["KH2"], default=float))
    # ---- the Upsilon's two pT classes (cells with pair pT 8-15: 2, 7, 12, 17; 15-40: 3, 8, 13, 18)
    ups = res["configurations"]["Ups|weighted"]
    for v in pts:
        rc = ups["variants"][v]["cells"]
        lo = HF.combine([rc[k]["s"] for k in ("2", "7", "12", "17") if k in rc and k not in ups["excluded_cells"]],
                        [rc[k]["err_s"] for k in ("2", "7", "12", "17") if k in rc and k not in ups["excluded_cells"]])
        hi = HF.combine([rc[k]["s"] for k in ("3", "8", "13", "18") if k in rc and k not in ups["excluded_cells"]],
                        [rc[k]["err_s"] for k in ("3", "8", "13", "18") if k in rc and k not in ups["excluded_cells"]])
        ups["variants"][v]["s_by_pt_class"] = {"8-15": [lo["mean"], lo["err"]], "15-40": [hi["mean"], hi["err"]],
                                               "difference": [hi["mean"] - lo["mean"], float(np.hypot(hi["err"], lo["err"]))]}
        print("Ups %-4s s(8-15) %.4f+-%.4f  s(15-40) %.4f+-%.4f  difference %+.4f+-%.4f" % (v, lo["mean"], lo["err"], hi["mean"], hi["err"],
              hi["mean"] - lo["mean"], np.hypot(hi["err"], lo["err"])))
    res["wall_s"] = time.time() - t0
    json.dump(res, open(os.path.join(HERE, "sf_heldout_fit.json"), "w", encoding="utf-8"), indent=1, default=float)
    np.savez_compressed(os.path.join(HERE, "sf_heldout_curves.npz"), **curves)
    print("done %.0f s" % (time.time() - t0))
    if not res["KH2"]["pass"]:
        raise SystemExit("KNOWN ANSWER FAILED: stop.")


if __name__ == "__main__":
    main()
