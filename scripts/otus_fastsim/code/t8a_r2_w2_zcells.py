
# -*- coding: utf-8 -*-
"""T8a-r2 W2: Z anchor cells merged to |eta| x (15-200 GeV)."""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")))
from otus_fastsim.anchors import fit as af  # noqa: E402

def as_map(res):
    p = res.params
    if isinstance(p, dict):
        return dict(p), dict(res.errors)
    return (dict(zip(res.names, np.asarray(p, float))),
            dict(zip(res.names, np.asarray(res.errors, float))))

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a-r2"
OUT.mkdir(parents=True, exist_ok=True)
ETA_LABELS = ["e0", "e1", "e2", "e3"]
ETA_RANGES = [(0.0, 0.6), (0.6, 1.2), (1.2, 1.8), (1.8, 2.4)]

t0 = time.time()
d = np.load(Path(r"D:\otus_program_data\otus_fastsim\anchors") / "data_hist_v2.npz")
hist = d["hist_z"]
n_win = d["n_window_z"]
prev = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a" / "U4_anchor_fits.json").read_text(encoding="utf-8"))["cells"]

cells = {}
for ieta, lab in enumerate(ETA_LABELS):
    i3, i4 = ieta * 5 + 3, ieta * 5 + 4
    counts = hist[i3].astype(float) + hist[i4].astype(float)
    n_win_m = int(n_win[i3]) + int(n_win[i4])
    res = af.fit_poisson_data(counts, "z", background="exponential", sigma0=1.0)
    chi2, ndf = float(res.chi2), int(res.ndf)
    scale = max(1.0, float(np.sqrt(chi2 / ndf))) if ndf > 0 and np.isfinite(chi2) else float("nan")
    old = prev.get("%s_p4" % lab, {})
    on = old.get("nominal", {})
    old_chi2ndf = on.get("chi2_ndf")
    if old_chi2ndf is None and on.get("chi2") is not None and on.get("ndf"):
        old_chi2ndf = float(on["chi2"]) / float(on["ndf"])
    old_chi2ndf = float(old_chi2ndf) if old_chi2ndf is not None else None
    pm, em = as_map(res)
    cells[lab] = {
        "label": lab, "ieta": ieta, "abseta": list(ETA_RANGES[ieta]), "apt": [15.0, 200.0],
        "merged_from": ["%s_p3" % lab, "%s_p4" % lab],
        "n_window": n_win_m, "n_old_p3": int(n_win[i3]), "n_old_p4": int(n_win[i4]),
        "params": pm, "errors": em, "chi2": chi2, "ndf": ndf,
        "chi2_ndf": chi2 / ndf if ndf else float("nan"), "error_scale": scale,
        "mu_err_scaled_MeV": float(em.get("mu", float("nan")) * 1000.0 * scale),
        "sigma_err_scaled_MeV": float(em.get("sigma", float("nan")) * 1000.0 * scale),
        "converged": bool(res.converged), "at_bound": dict(res.at_bound),
        "old_p4_chi2_ndf": old_chi2ndf,
        "worse_than_old_p4": (old_chi2ndf is not None and np.isfinite(chi2) and ndf > 0 and (chi2 / ndf) > old_chi2ndf),
    }

n_worse = sum(1 for c in cells.values() if c["worse_than_old_p4"])
fallback = n_worse >= 2
payload = {
    "task": "T8a-r2 W2", "step": "W2_z_cells_merged",
    "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "definition": {"eta_edges": [0.0, 0.6, 1.2, 1.8, 2.4], "pbar_t_range_GeV": [15.0, 200.0],
                   "note": "ipt 3 (15-40) and ipt 4 (40-200) merged; grid rules, window, model and error scaling unchanged"},
    "model": {"region": "z", "shape": "voigt", "gamma_fixed_GeV": 0.5 * af.NATURAL_WIDTH["z"],
              "background": "exponential", "objective": "poisson_deviance",
              "window": list(af.WINDOWS["z"][:2]), "bin_width": af.WINDOWS["z"][2]},
    "cells": cells,
    "fallback_rule": {"criterion": "if >=2 of the 4 merged cells have chi2/ndf higher than the matching old ipt=4 cell, revert to the old 8 cells with e0_p3 dropped",
                      "n_worse_than_old_p4": n_worse, "triggered": fallback},
    "wall_s": time.time() - t0,
}
(OUT / "W2_z_cells.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
for k, c in cells.items():
    q = c["params"]
    print(k, "n=%d" % c["n_window"], "mu=%.2f MeV" % (q["mu"] * 1000), "sigma=%.2f MeV" % (q["sigma"] * 1000),
          "chi2/ndf=%.3f" % c["chi2_ndf"], "old_p4=%.3f" % (c["old_p4_chi2_ndf"] or float("nan")),
          "worse" if c["worse_than_old_p4"] else "ok", c["at_bound"])
print("n_worse", n_worse, "fallback", fallback, "wall %.1f s" % payload["wall_s"])
