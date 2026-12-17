# -*- coding: utf-8 -*-
"""The background layer of the twelve-parameter fit on the J/psi data under the rule (probe; CPU).

Label: probe; my check (Fable).  Numbers not to be quoted.
The layer's own code is used unchanged (probes/2026-11-29_background_layer/bg_fitlayer.py: main()); only the three
paths it reads and writes are pointed at a folder of this probe.  One folder per variant:

  variant   opposite sign   same-sign template     model share f_J            purpose
  check     os_all          ss_all                 old                        known answer: gives back the old layer
  all       os_rule         ss_all                 old                        the rule on the data; main template
  kept      os_rule         ss_kept                old                        the other template (same track requirement)
  all_f     os_rule         ss_all                 the new engine's           + the model's share from the model of this
                                                   (tp_fshare.npz)             probe (written by tp_build.py); made on request
  kept_f    os_rule         ss_kept                the new engine's           the other template with that share; on request
  <base>_<tag>:<path to a share file>   in general: the base's arrays with the model's share f_J of that file
            (all_f: tables_J_both; all_m, kept_m: tables_J_mix, the model with the signed opening-angle table)
The Z arrays are copied from the old cache in every variant (the Z data are not touched by the rule).

Known answer (written before the first run, 2026-12-04):
  KL0  variant "check": every array of bg_fitlayer_arrays.npz equals the old one to 1e-5 relative to the array's
       largest |value| (tp_data.py's KD1: two pairs changed bin), and the eight fitted (k0, k1, B) to 1e-4 relative
       (k1: 1e-4 of |k0|).
Predictions (2026-12-04, before the first run; probability):
  PL1 (0.7)  variant "all": the window's background share B / window falls in every cell against the old layer
             (the drop removes pairs with a muon without a global track, a class the same-sign sample is full of).
  PL2 (0.6)  variant "all": chi2/ndf of the layer's own control fit stays below 3.0 in every cell (old: 0.7 to 2.6).
  PL3 (0.6)  variant "kept": the fitted B agrees with variant "all" within 2 of its own errors in the five cells
             with at least 40 kept same-sign pairs per bin (2, 3, 7, 8, 12); cells 17 and 18 (fewer than 10 per
             bin) are not expected to agree.
usage: python -B tp_layer.py [variant ...]    (default: check all kept)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
LAYER = os.path.join(PROBES, "2026-11-29_background_layer")
sys.path.insert(0, LAYER)
sys.stdout.reconfigure(encoding="utf-8")
import bg_fitlayer as F  # noqa: E402

B = F.B
_SHAPE = F.shape_tests


def _shape_guarded(rec, rng, width):
    """The layer's K2 (a diagnostic on the first and the last cell) needs window bins with more than 20 template
    entries; the kept same-sign template has none in cell 18.  There the test is recorded as not run."""
    if not np.any(rec["sw"] > 20):
        return {"not_run": "no window bin with more than 20 template entries", "largest_template_bin": float(rec["sw"].max())}
    return _SHAPE(rec, rng, width=width)


F.shape_tests = _shape_guarded
CELLS = (2, 3, 7, 8, 12, 13, 17, 18)
VARIANTS = {"check": ("os_all", "ss_all", None), "all": ("os_rule", "ss_all", None), "kept": ("os_rule", "ss_kept", None)}


def build(variant, fshare=None):
    """Write <variant>/cache.npz and run the layer on it."""
    base = variant.split("_", 1)[0]                                      # "all_f", "kept_m", ...: the base's arrays
    assert base in VARIANTS, "unknown base variant %r in %r" % (base, variant)   # no silent default (2026-12-04)
    assert (base == variant) == (fshare is None), "a tagged variant needs a share file, a plain one takes none"
    osk, ssk, _ = VARIANTS[base]
    d = np.load(os.path.join(HERE, "tp_data.npz"))
    old = np.load(os.path.join(LAYER, "cache.npz"))
    out = {k: old[k] for k in ("os_Z", "ss_Z", "f_Z")}
    out["os_J"], out["ss_J"] = d[osk], d[ssk]
    out["f_J"] = old["f_J"] if fshare is None else np.load(fshare)["f_J"]
    folder = os.path.join(HERE, "layer_" + variant)
    os.makedirs(folder, exist_ok=True)
    np.savez(os.path.join(folder, "cache.npz"), **out)
    B.CACHE = os.path.join(folder, "cache.npz")
    F.OUTJ, F.OUTN = os.path.join(folder, "bg_fitlayer.json"), os.path.join(folder, "bg_fitlayer_arrays.npz")
    F.main()
    return folder


def fits(folder):
    d = json.load(open(os.path.join(folder, "bg_fitlayer.json"), encoding="utf-8"))["J"]
    return {c: d[str(c)]["fit"] for c in CELLS}


def main():
    todo = sys.argv[1:] or ["check", "all", "kept"]
    res = {}
    for v in todo:
        fs = None
        if v not in VARIANTS:                                  # "all_f:<path to the share file>"
            v, fs = v.split(":", 1)
        print("=== variant %s" % v, flush=True)
        res[v] = fits(build(v, fs))
    old = fits(LAYER)
    rep = {"label": "probe; the background layer on the J/psi data under the rule", "cells": list(CELLS), "old": old, "variants": res}
    if "check" in res:
        a0, a1 = np.load(os.path.join(LAYER, "bg_fitlayer_arrays.npz")), np.load(os.path.join(HERE, "layer_check", "bg_fitlayer_arrays.npz"))
        worst = 0.0
        for k in a0.files:
            if k.startswith("J_"):
                worst = max(worst, float(np.abs(a1[k] - a0[k]).max() / max(np.abs(a0[k]).max(), 1e-300)))
        wf = max(max(abs(res["check"][c]["k0"] / old[c]["k0"] - 1), abs(res["check"][c]["k1"] - old[c]["k1"]) / abs(old[c]["k0"]), abs(res["check"][c]["B"] / old[c]["B"] - 1)) for c in CELLS)
        rep["KL0"] = {"largest_relative_array_difference": worst, "largest_relative_fit_difference": wf, "pass": bool(worst < 1e-5 and wf < 1e-4)}
        print("KL0 " + json.dumps(rep["KL0"]))
    hdr = "%-7s" + " %9s" * 8
    row = lambda name, f: print(hdr % ((name,) + tuple(f(c) for c in CELLS)))
    print(hdr % (("cell",) + CELLS))
    for name, fd in [("old", old)] + list(res.items()):
        row(name + " k0", lambda c: "%.3f" % fd[c]["k0"])
        row(name + " k1", lambda c: "%+.3f" % fd[c]["k1"])
        row(name + " B", lambda c: "%.0f" % fd[c]["B"])
        row(name + " sB", lambda c: "%.0f" % fd[c]["sB"])
        row(name + " B/w", lambda c: "%.4f" % fd[c]["B_over_window"])
        row(name + " t", lambda c: "%.3f" % fd[c]["t"])
        row(name + " c2", lambda c: "%.2f" % fd[c]["chi2_ndf"])
    P = {}
    if "all" in res:
        P["PL1"] = bool(all(res["all"][c]["B_over_window"] < old[c]["B_over_window"] for c in CELLS))
        P["PL2"] = bool(all(res["all"][c]["chi2_ndf"] < 3.0 for c in CELLS))
    if "all" in res and "kept" in res:
        P["PL3"] = bool(all(abs(res["kept"][c]["B"] - res["all"][c]["B"]) < 2.0 * res["kept"][c]["sB"] for c in (2, 3, 7, 8, 12)))
        rep["kept_minus_all_in_kept_errors"] = {str(c): (res["kept"][c]["B"] - res["all"][c]["B"]) / res["kept"][c]["sB"] for c in CELLS}
        print("B(kept) - B(all) in errors of kept: " + " ".join("%+.2f" % rep["kept_minus_all_in_kept_errors"][str(c)] for c in CELLS))
    rep["predictions"] = P
    print("predictions " + json.dumps(P))
    tag = "_".join(sorted(res))
    json.dump(rep, open(os.path.join(HERE, "tp_layer_%s.json" % tag), "w", encoding="utf-8"), indent=1, default=float)


if __name__ == "__main__":
    main()
