# -*- coding: utf-8 -*-
"""Background layer for the data stage: the same-sign template with k = (k0, k1) as a nuisance parameter.

For every cell and every mass bin of the window the layer gives the background's description
    b(m) = (k0 + k1 x) * SS(m),        x = (m - m_res) / (half range),
with the SS histogram of the same cell as the shape, and the four numbers the fit needs per bin:
    count B, within-bin mean mass mu, within-bin variance v, within-bin mean charge qbar,
with their covariance (the k block is correlated across the bins of a cell; the charge line too).

Only the control regions [60,76), [106,120) (Z) and [2.70,2.90), [3.30,3.50) (J/psi) determine k; the window's own
counts do not enter k, so the window's count statistic keeps its information about the signal.  k has the Gaussian
prior N(u, cov_u) of the control-region weighted least squares; that prior is how the fit treats k as a nuisance.

Fit interface: the prediction for a bin is the two-sample mixture of model(theta) and the background,
    count = N_m + B,  mean = (N_m m_m + B mu) / (N_m + B),
    var = [N_m (v_m + m_m^2) + B (v + mu^2)] / (N_m + B) - mean^2,  charge = (N_m q_m + B qbar) / (N_m + B),
and the covariance of the raw data's statistics is the data's Poisson part (per entry, from the entries) plus the
background part, which the layer hands over as the Jacobian of the mixture with respect to (B, mu, v, qbar) times
the layer's covariance; k is profiled with its prior.  Nothing of the window enters the background estimate, so the
window's data are used once.

Pre-registered known answers, written 2026-11-29 01:55 PST before any run:
  K1a  pull width of the window's background count, pooled over cells and bins: 1 +- 0.05
  K1e  joint chi2 / ndf per cell of (B_hat - B_true) with the full count covariance: 0.95 to 1.05
  K2   a quadratic truth read with the linear form: bias of the window count and of its mean mass, reported,
       expected below 1% and below 3 MeV; no pass line (it becomes a systematic)
  K3   the template's noise inflates the count's error by less than 20% over the control fit alone, every cell
Correction to the design made before the run: the pre-registered K1b to K1d (pulls of mu, v and qbar) are dropped;
their truth would be drawn from the same asymptotic normal that gives their error, so the pull would be 1 by
construction.  Their variances are reported instead (sigma(mu) = sigma/sqrt(s), and likewise for v and qbar).

Correction to K3, written 2026-11-29 01:32 PST before stage 2 was run: the window's same-sign counts are drawn
from their own Poisson, so the template's own noise is a real part of the layer's error and a line on its size would
be a statement about the data, not about the layer.  K3 therefore becomes the covariance's own known answer: over 4000
toys the empirical covariance of the window's background count must agree with the layer's covariance to 5 percent on
the diagonal and 10 percent (in units of the correlation) off it; the inflation over the control fit alone is reported
without a line.  K1a's toy, as written, held the control data fixed and so would have shown a pull width below 1 by
construction; the toys now draw the control bins as well (bin/known.py), which is the amendment that made K1a test
something.

usage: python -B bg_layer.py stage1     (GPU: the data's per-bin sums, the model's signal shares)
       python -B bg_layer.py stage2     (CPU: k, the background's description and covariance, the known answers)
"""
import glob
import json
import os
import sys

import numpy as np


os.environ.setdefault("G3FIT3_GPU_RNG", "torch")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, "task_book", "G3_payload"), os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"),
           os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

SETUP = {
    "Z": {"cells": (4, 8, 9, 13, 14, 19), "edges": np.arange(60.0, 120.01, 1.0),
          "ctrl": ((60.0, 76.0), (106.0, 120.0)), "win": (81.0, 101.0), "steps": None},
    "J": {"cells": (2, 3, 7, 8, 12, 13, 17, 18), "edges": np.round(np.arange(2.60, 3.5501, 0.01), 2),
          "ctrl": ((2.70, 2.90), (3.30, 3.50)), "win": (2.95, 3.25), "steps": (8.0, 13.0)},
}
ALL_J = (1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18)
MRES = {"Z": 91.1876, "J": 3.0969}
N_OS = 9            # 0 count, 1..4 sum x^k, 5 sum qv, 6 sum qv^2, 7 sum x qv, 8 sum x^2 qv
N_SS = 5            # 0 count, 1..4 sum x^k
K_TRUE = (1.5, 0.3)
SEED = 20261129
CACHE = os.path.join(HERE, "cache.npz")
OUTJ = os.path.join(HERE, "bg_layer.json")
OUTN = os.path.join(HERE, "bg_layer_arrays.npz")


def masks(res):
    s = SETUP[res]
    c = 0.5 * (s["edges"][1:] + s["edges"][:-1])
    win = (c > s["win"][0]) & (c < s["win"][1])
    lo = (c > s["ctrl"][0][0]) & (c < s["ctrl"][0][1])
    hi = (c > s["ctrl"][1][0]) & (c < s["ctrl"][1][1])
    x = (c - MRES[res]) / (0.5 * (s["edges"][-1] - s["edges"][0]))
    return c, win, lo, hi, x


# --------------------------------------------------------------------------------------------- stage 1 (GPU)
def data_hists(res):
    """Per cell over the full range: opposite-sign sums (count, x..x^4, qv, qv^2, x qv, x^2 qv) and same-sign sums
    (count, x, x^2, x^3, x^4)."""
    s = SETUP[res]
    e, cells, nb = s["edges"], s["cells"], s["edges"].size - 1
    n = len(cells)
    os_h = np.zeros((n, N_OS, nb))
    ss_h = np.zeros((n, N_SS, nb))
    from otus_fastsim.anchors import cells as grid
    for folder, ss in (("dimuon_pairs_v1", False), ("dimuon_pairs_ss_v1", True)):
        for p in sorted(glob.glob(os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", folder, "part-*.npz"))):
            with np.load(p) as d:
                m = np.asarray(d["m"], dtype=np.float64)
                keep = (np.asarray(d["nMuon"]) == 2) & (m >= e[0]) & (m < e[-1])
                v = {k: np.asarray(d[k][keep], dtype=np.float64) for k in ("pt1", "eta1", "pt2", "eta2", "q1")}
                m = m[keep]
            if s["steps"] is not None:
                ok = (np.minimum(v["pt1"], v["pt2"]) >= s["steps"][0]) & (np.maximum(v["pt1"], v["pt2"]) >= s["steps"][1])
                v, m = {k: y[ok] for k, y in v.items()}, m[ok]
            cell = np.asarray(grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])["cell"])
            x = m - MRES[res]
            ib = np.clip(np.searchsorted(e, m, side="right") - 1, 0, nb - 1)
            i1, i2 = 1.0 / v["pt1"], 1.0 / v["pt2"]
            qv = np.where(v["q1"] > 0, i1 - i2, i2 - i1)
            ci = np.full(cell.size, -1, dtype=np.int64)
            for j, c in enumerate(cells):
                ci[cell == c] = j
            k = ci >= 0
            idx = ci[k] * nb + ib[k]
            xx, qq = x[k], qv[k]
            if ss:
                feats = (np.ones_like(xx), xx, xx ** 2, xx ** 3, xx ** 4)
                for a, w in enumerate(feats):
                    ss_h[:, a, :] += np.bincount(idx, weights=w, minlength=n * nb).reshape(n, nb)
            else:
                feats = (np.ones_like(xx), xx, xx ** 2, xx ** 3, xx ** 4, qq, qq * qq, xx * qq, xx * xx * qq)
                for a, w in enumerate(feats):
                    os_h[:, a, :] += np.bincount(idx, weights=w, minlength=n * nb).reshape(n, nb)
    return os_h, ss_h


def model_share(res, pool_z, pool_j, w_j):
    """The model's signal share per bin, normalised over the full range, for every cell at theta = 0."""
    import torch
    import g3fit3_gpu as GG
    s = SETUP[res]
    all_cells = s["cells"] if res == "Z" else ALL_J
    nb, per = s["edges"].size - 1, (48 if res == "Z" else 12)
    pool = pool_z if res == "Z" else pool_j
    weights = None if res == "Z" else w_j
    GG.setup()
    P = GG.pool_to_device(pool)
    m = GG.make_model(res, P, np.arange(pool["n"]), [SEED], n_rep=1, weights=weights)
    par = GG.G.par4(None)
    h = torch.zeros(len(all_cells) * nb, dtype=torch.float64, device=GG.S["dev"])
    e = torch.as_tensor(s["edges"], device=GG.S["dev"])
    with torch.no_grad():
        for ch in m["chunks"]:
            b, mass, _, _ = GG.chunk_entries(res, ch, par)
            ok = (b >= 0) & (mass >= float(s["edges"][0])) & (mass < float(s["edges"][-1]))
            row = torch.div(b[ok], per, rounding_mode="floor")
            ib = torch.clamp(torch.searchsorted(e, mass[ok].contiguous(), right=True) - 1, 0, nb - 1)
            w = torch.ones_like(mass[ok]) if ch["w"] is None else ch["w"][ok]
            h.index_add_(0, row * nb + ib, w)
    GG.free(m)
    h = h.reshape(len(all_cells), nb).cpu().numpy()[[all_cells.index(c) for c in s["cells"]]]
    return h / h.sum(axis=1, keepdims=True)


def pools():
    import jpsi_weight as JW
    files = sorted(glob.glob("D:/otus_program_data/ZTG1-r/part_*.bin"))[:24]
    a = np.concatenate([np.fromfile(p, dtype=np.float32).reshape(-1, 22) for p in files])
    cat = lambda i, j: np.concatenate([a[:, i], a[:, j]])
    z = {"n": int(a.shape[0]), "q": cat(6, 10).astype(np.int8), "pt": cat(3, 7).astype(np.float32),
         "gpt": cat(3, 7).astype(np.float64), "eta": cat(4, 8).astype(np.float32), "phi": cat(5, 9).astype(np.float32)}
    del a
    rec = JW.load_recipe(os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights", "jpsi_weight_recipe.npz"))
    with np.load("D:/otus_program_data/probe_cache/jpsi_weights_2026-11-28/model_hi_000_100.npz") as zc:
        M = {k: zc[k] for k in zc.files}
    f64 = lambda k: M[k].astype(np.float64)
    w = JW.weight(rec, f64("pt_pre"), f64("absy_pre"), f64("mu_lo"), f64("mu_hi"), f64("absy"))
    keep = np.flatnonzero(w > 0)[:10000000]
    cj = lambda a_, b_: np.concatenate([M[a_][keep], M[b_][keep]])
    j = {"n": int(keep.size), "q": cj("q1", "q2").astype(np.int8), "pt": cj("pt1", "pt2").astype(np.float32),
         "gpt": cj("pt1", "pt2").astype(np.float64), "eta": cj("eta1", "eta2").astype(np.float32),
         "phi": cj("phi1", "phi2").astype(np.float32)}
    return z, j, w[keep]


def stage1():
    z, j, wj = pools()
    out = {}
    for res in ("Z", "J"):
        os_h, ss_h = data_hists(res)
        f = model_share(res, z, j, wj)
        out["os_" + res], out["ss_" + res], out["f_" + res] = os_h, ss_h, f
        win = masks(res)[1]
        print(res, "os window", os_h[:, 0, win].sum(1).round(0).astype(int).tolist(),
              "ss window", ss_h[:, 0, win].sum(1).round(0).astype(int).tolist(), flush=True)
    np.savez(CACHE, **out)
    print("wrote", CACHE, flush=True)


# --------------------------------------------------------------------------------------------- stage 2 (CPU)
def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    {"stage1": stage1, "stage2": stage2}[sys.argv[1]]()


if __name__ == "__main__":
    main()
