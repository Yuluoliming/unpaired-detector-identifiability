# -*- coding: utf-8 -*-
"""How much the layer's f_J moves when the model sample's weight changes (probe; numbers not to be quoted).

Written 2026-11-29 04:05 PST.  Why: the stop clause says one turn of B -> data signal -> spectrum -> weight
-> f -> B is expected to be enough.  The first link is B -> the weight, which changes by about 0.2 per cent
when B changes by 2 per cent.  This script measures the other link directly: how f_J (the model's share of
the window and of the control bands) responds to a change of the weight.  Two gross reweightings are used,
at the 50 per cent level, so that a 0.2 per cent change can be bounded rather than assumed.

Known answer, written before the run: the baseline (the old recipe) must reproduce cache.npz's f_J to 1e-9.

usage: python -B fcons.py     (GPU; about two minutes)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (os.path.join(ROOT, "task_book", "G3_payload"),
          os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"),
          os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights"),
          os.path.join(ROOT, "probes", "2026-11-29_background_layer")):
    sys.path.insert(0, p)
import bg_layer as B      # noqa: E402
import jpsi_weight as JW  # noqa: E402

MODEL = "D:/otus_program_data/probe_cache/jpsi_weights_2026-11-28/model_hi_000_100.npz"
RECIPE = os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights", "jpsi_weight_recipe.npz")
CACHE = os.path.join(ROOT, "probes", "2026-11-29_background_layer", "cache.npz")
OUT = os.path.join(HERE, "fcons.json")
N_USE = 10_000_000


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rec = JW.load_recipe(RECIPE)
    with np.load(MODEL) as zc:
        M = {k: zc[k] for k in zc.files}
    f64 = lambda k: M[k].astype(np.float64)
    w = JW.weight(rec, f64("pt_pre"), f64("absy_pre"), f64("mu_lo"), f64("mu_hi"), f64("absy"))
    keep = np.flatnonzero(w > 0)[:N_USE]
    cj = lambda a_, b_: np.concatenate([M[a_][keep], M[b_][keep]])
    pool = {"n": int(keep.size), "q": cj("q1", "q2").astype(np.int8),
            "pt": cj("pt1", "pt2").astype(np.float32), "gpt": cj("pt1", "pt2").astype(np.float64),
            "eta": cj("eta1", "eta2").astype(np.float32), "phi": cj("phi1", "phi2").astype(np.float32)}
    w0 = w[keep]
    y_pre, pt_pre = f64("absy_pre")[keep], f64("pt_pre")[keep]
    variants = {"baseline (the old recipe)": w0,
                "forward weighted up 50 per cent": w0 * (1.0 + 0.5 * (y_pre > 0.8)),
                "pT weighted up as (pT/30)^2": w0 * (pt_pre / 30.0) ** 2,
                "pT weighted down as (pT/30)^-2": w0 * (pt_pre / 30.0) ** -2}
    c, win, lo, hi, _x = B.masks("J")
    f = {}
    for name, wv in variants.items():
        f[name] = B.model_share("J", None, pool, wv)
        print("%-36s window %s ; control %s" % (name,
              np.round(f[name][:, win].sum(1), 6).tolist(), np.round(f[name][:, lo | hi].sum(1), 6).tolist()), flush=True)
    z = np.load(CACHE)
    fcache = z["f_J"]
    out = {"baseline_against_cache_max_abs": float(np.max(np.abs(f["baseline (the old recipe)"] - fcache)))}
    base = f["baseline (the old recipe)"]
    out["window_control_baseline"] = {"window": base[:, win].sum(1).tolist(), "control": base[:, lo | hi].sum(1).tolist()}
    for name in variants:
        if name.startswith("baseline"):
            continue
        d = np.abs(f[name] - base)
        dw = np.abs(f[name][:, win].sum(1) - base[:, win].sum(1))
        dc = np.abs(f[name][:, lo | hi].sum(1) - base[:, lo | hi].sum(1))
        out[name] = {"max_abs_change_of_f_bin": float(d.max()),
                     "max_abs_change_window_sum": float(dw.max()),
                     "max_abs_change_control_sum": float(dc.max()),
                     "rel_change_window": float((dw / base[:, win].sum(1)).max()),
                     "rel_change_control": float((dc / base[:, lo | hi].sum(1)).max())}
        print("%-36s window sum |df| %.3e (rel %.3e) ; control sum |df| %.3e (rel %.3e)"
              % (name, dw.max(), (dw / base[:, win].sum(1)).max(),
                 dc.max(), (dc / base[:, lo | hi].sum(1)).max()), flush=True)
    out["cache_f_source_note"] = "the layer's f_J came from jpsi_weight_recipe.npz (step4 tables), not from the v5 recipe"
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
