# -*- coding: utf-8 -*-
"""One turn of the loop B -> data signal -> spectrum -> weight -> f -> B, on the J/psi side.

Probe (sandbox seeds; numbers not to be quoted).

Reads
  probes/2026-11-29_bg_weight_loop/jpsi_weight_recipe_v5_layerb.npz   the weight whose B comes from the layer
  D:/otus_program_data/probe_cache/jpsi_weights_2026-11-28/model_hi_000_100.npz   the model sample
  probes/2026-11-29_background_layer/cache.npz                        the data histograms and the old f
Writes
  probes/2026-11-29_bg_weight_loop/cache_layerb.npz                   cache.npz with f_J replaced
  probes/2026-11-29_bg_weight_loop/loop1.json                         f's change and B_1 against B_0

What it does: the layer's f_J was measured with the probe weight, whose spectrum was fitted from a data
signal subtracted with the probe-level same-sign template's B.  Here f_J is measured again with the weight
whose B is the layer's own (b_for_weights.json), and the layer's four-parameter fit is redone.  The stop
clause asks whether |B_1 - B_0| <= 0.1 sB_0 in every cell.

usage: python -B loop1.py      (GPU; about two minutes)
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
import bg_fitlayer as F   # noqa: E402
import jpsi_weight as JW  # noqa: E402

RECIPE = os.path.join(HERE, "jpsi_weight_recipe_v5_layerb.npz")
MODEL = "D:/otus_program_data/probe_cache/jpsi_weights_2026-11-28/model_hi_000_100.npz"
CACHE_IN = os.path.join(ROOT, "probes", "2026-11-29_background_layer", "cache.npz")
CACHE_OUT = os.path.join(HERE, "cache_layerb.npz")
OUT = os.path.join(HERE, "loop1.json")
N_USE = 10_000_000


def j_pool():
    """The J/psi model pool weighted by the recipe, built the way bg_layer.pools() builds it."""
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
    return pool, w[keep]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if not os.path.exists(RECIPE):
        raise SystemExit("no %s: run v5_with_layer_b.py first" % RECIPE)
    with open(os.path.join(ROOT, "probes", "2026-11-29_background_layer", "b_for_weights.json"), encoding="utf-8") as f:
        bfw = json.load(f)["cells"]["J"]
    pool, wj = j_pool()
    print("model pool %d rows, weight sum %.4g" % (pool["n"], float(wj.sum())), flush=True)
    f1 = B.model_share("J", None, pool, wj)

    z = dict(np.load(CACHE_IN))
    f0 = z["f_J"]
    np.savez(CACHE_OUT, **{**z, "f_J": f1})
    print("wrote", CACHE_OUT, flush=True)

    cells = B.SETUP["J"]["cells"]
    out = {}
    for i, cell in enumerate(cells):
        df = f1[i] - f0[i]
        out[str(cell)] = {"f_change_max_abs": float(np.max(np.abs(df))),
                          "f_change_rel": float(np.max(np.abs(df)) / max(np.max(f0[i]), 1e-12))}
    summ, arrs = F.layer({"os_J": z["os_J"], "ss_J": z["ss_J"], "f_J": f1}, "J")
    for cell in cells:
        rec = {k: arrs["J_%d_%s" % (cell, k)] for k in
               ("xc", "dc", "fc", "sc", "xw", "dw", "fw", "sw", "s0", "mu_b", "v_b", "var_mu", "var_v",
                "cov_muv", "q_b", "Vq", "q_cov", "q_beta", "sd2")}
        s = F.fit(rec, N_m0=float(rec["dw"].sum()) * 0.9)
        s = F.fit(rec, N_m0=float(s["u"][0]))
        B0 = float(bfw[str(cell)]["B"])
        sB0 = float(bfw[str(cell)]["sB"])
        out[str(cell)].update({"B_0": B0, "sB_0": sB0, "B_1": float(s["B"]), "sB_1": float(s["sB"]),
                               "move_over_sB": float((s["B"] - B0) / sB0),
                               "chi2_ndf_1": float(s["chi2"] / s["ndf"])})
        print("J %2d | f change %.2e (rel %.3e) | B0 %9.1f +- %6.1f | B1 %9.1f | move %+.3f sB | chi2/ndf %.2f"
              % (cell, out[str(cell)]["f_change_max_abs"], out[str(cell)]["f_change_rel"], B0, sB0,
                 s["B"], out[str(cell)]["move_over_sB"], out[str(cell)]["chi2_ndf_1"]), flush=True)
    worst = max(abs(v["move_over_sB"]) for v in out.values())
    out["_summary"] = {"worst_abs_move_over_sB": float(worst),
                       "stop_clause_line": 0.1,
                       "passed": bool(worst <= 0.1),
                       "recipe": os.path.basename(RECIPE)}
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
    print("worst |B1-B0|/sB0 = %.3f (line 0.1) -> %s" % (worst, "one round is enough" if worst <= 0.1 else "NOT converged"), flush=True)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
