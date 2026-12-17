# -*- coding: utf-8 -*-
"""otus_analysis.background.layer -- the background layer's files, cells and the data's window numbers.

Does: names the cells and the mass binning of each resonance, loads a layer folder (the arrays and the layer's
own fit per cell), reads the data's four window numbers from that folder's cache, and gives the two numerical
helpers the likelihood needs (a per-row-jittered Cholesky, the same-sign template's local over-dispersion).
Reads: <layer>/bg_fitlayer_arrays.npz, <layer>/bg_fitlayer.json, <layer>/cache.npz; optionally an npz of
replacement model shares in the control bins.  Writes: nothing.

Where the pieces come from (functions and constants identical, checked by tests/test_verbatim.py):
    SETUP, ALL_J, MRES, masks   probes/2026-11-29_background_layer/bg_layer.py
    CELLS, KEYS, _safe_chol     probes/2026-11-29_background_layer/bg_joint.py
    dispersion                  probes/2026-11-29_fit_library/kctrl3.py
New here (same arithmetic as the originals, which read module globals instead of arguments):
    load(layer)                 bg_joint.load, which read bg_fitlayer.OUTN / OUTJ (patched by fitv4.configure)
    data_four(layer, res)       kfit.data_four, which read kfit.LAYER
    control_shares(...)         fitv4.install_z_control_shares, which wrapped kfit.layer_arrays
"""
import json
import os

import numpy as np

SETUP = {
    "Z": {"cells": (4, 8, 9, 13, 14, 19), "edges": np.arange(60.0, 120.01, 1.0),
          "ctrl": ((60.0, 76.0), (106.0, 120.0)), "win": (81.0, 101.0), "steps": None},
    "J": {"cells": (2, 3, 7, 8, 12, 13, 17, 18), "edges": np.round(np.arange(2.60, 3.5501, 0.01), 2),
          "ctrl": ((2.70, 2.90), (3.30, 3.50)), "win": (2.95, 3.25), "steps": (8.0, 13.0)},
}
ALL_J = (1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18)
MRES = {"Z": 91.1876, "J": 3.0969}
CELLS = {"Z": (4, 8, 9, 13, 14), "J": (2, 3, 7, 8, 12, 13, 17, 18)}
KEYS = ("xc", "dc", "fc", "sc", "xw", "dw", "fw", "sw", "s0", "mu_b", "v_b", "var_mu", "var_v",
        "cov_muv", "q_b", "Vq", "sd2")

ARRAYS = "bg_fitlayer_arrays.npz"
FITS = "bg_fitlayer.json"
CACHE = "cache.npz"


def masks(res):
    s = SETUP[res]
    c = 0.5 * (s["edges"][1:] + s["edges"][:-1])
    win = (c > s["win"][0]) & (c < s["win"][1])
    lo = (c > s["ctrl"][0][0]) & (c < s["ctrl"][0][1])
    hi = (c > s["ctrl"][1][0]) & (c < s["ctrl"][1][1])
    x = (c - MRES[res]) / (0.5 * (s["edges"][-1] - s["edges"][0]))
    return c, win, lo, hi, x


def _safe_chol(C):
    """Cholesky with a *per-row* jitter: the four numbers' variances span 15 orders of magnitude
    (the window's total ~1e6, its variance's variance ~1e-10), so a jitter sized by the trace would
    swamp the small rows and inflate their quoted errors by a factor of 1e2. Sizing it by each row's
    own variance keeps it a rounding guard."""
    d = np.diag(C).copy()
    C = C + np.diag(np.where(d > 0.0, d, 1.0) * 1e-12)
    return np.linalg.cholesky(C)


safe_chol = _safe_chol


def dispersion(sc, xc):
    """Local over-dispersion index of a histogram, immune to the overall shape.

    For an interior bin, compare sc_i with the mean of its two neighbours inside the same
    side of the window:  r_i = sc_i - (sc_{i-1} + sc_{i+1})/2.  If the counts are Poisson,
    E[r_i^2] = mu_i + (mu_{i-1} + mu_{i+1})/4, and mu is estimated by the neighbours
    themselves.  The index is mean(r^2 / that).  One means Poisson; two means the bins
    scatter like a variance of twice the mean.
    """
    order = np.argsort(xc)
    dx = np.diff(xc[order])
    med = float(np.median(dx)) if dx.size else 1.0
    runs, cur = [], [int(order[0])]
    for i in range(1, order.size):
        b = int(order[i])
        if abs(xc[b] - xc[cur[-1]]) <= 3.0 * med:
            cur.append(b)
        else:
            runs.append(cur); cur = [b]
    runs.append(cur)
    num, den, n = 0.0, 0.0, 0
    for r in runs:
        r = np.array(sorted(r))
        if r.size < 5:
            continue
        v = sc[r].astype(float)
        r_i = v[1:-1] - 0.5 * (v[:-2] + v[2:])
        var = np.maximum(v[1:-1] + 0.25 * (v[:-2] + v[2:]), 1e-9)
        num += float(np.sum(r_i ** 2 / var)); den += r_i.size; n += r_i.size
    return num / max(den, 1.0), n


def load(layer):
    """{res: [rec per cell]} from a layer folder; rec holds the arrays (KEYS), 'ck' (the conditional k
    covariance), 'cell' and 'fit' (the layer's own N_m, N_c, k0, k1)."""
    a = np.load(os.path.join(layer, ARRAYS))
    with open(os.path.join(layer, FITS)) as fh:
        d = json.load(fh)
    recs = {}
    for res, cells in CELLS.items():
        recs[res] = []
        for cell in cells:
            rec = {k: a["%s_%d_%s" % (res, cell, k)] for k in KEYS}
            rec["ck"] = a["%s_%d_cov_k_cond" % (res, cell)]
            rec["cell"] = cell
            rec["fit"] = d[res][str(cell)]["fit"]
            recs[res].append(rec)
    return recs


def control_shares(recs, path, res="Z"):
    """Replace the model's shares in the control bins (rec['fc']) of one resonance by those of an npz with
    'cells' and 'fc' (cells x control bins).  In place; returns recs."""
    z = np.load(path)
    cells, fc = [int(c) for c in z["cells"]], np.asarray(z["fc"], float)
    for rec in recs[res]:
        new = fc[cells.index(int(rec["cell"]))]
        assert new.shape == np.shape(rec["fc"]), (res, rec["cell"], new.shape, np.shape(rec["fc"]))
        rec["fc"] = new.copy()
    return recs


def data_four(layer, res):
    """The data's four numbers per cell, from the layer cache's opposite-sign sums (window bins, unbiased
    variance): {cell: {"n_tot", "mom": [mean, var, mean charge]}}."""
    z = np.load(os.path.join(layer, CACHE))
    c, win, lo, hi, x = masks(res)
    iw = np.flatnonzero(win)
    out = {}
    for i, cell in enumerate(SETUP[res]["cells"]):
        h = z["os_" + res][i]
        n = float(h[0][iw].sum())
        s1 = float(h[1][iw].sum())
        s2 = float(h[2][iw].sum())
        q1 = float(h[5][iw].sum())
        mean = MRES[res] + s1 / n
        var = (s2 - s1 * s1 / n) / max(n - 1.0, 1.0)
        out[cell] = {"n_tot": n, "mom": np.array([mean, var, q1 / n])}
    return out


def window_sums(layer, res, k, n_tot, nw):
    """The data's window count, mean charge and charge second moment of cell index k, at the bin offset whose
    count equals n_tot (the search kcharge.measured does: the cache's arrays are longer than the window)."""
    osr = np.load(os.path.join(layer, CACHE))["os_" + res]
    cnt, qv, qv2 = osr[k][0], osr[k][5], osr[k][6]
    hit = [i for i in range(cnt.size - nw + 1) if abs(cnt[i:i + nw].sum() - n_tot) < 0.5]
    assert len(hit) == 1, (res, k, hit)
    i = hit[0]
    n = float(cnt[i:i + nw].sum())
    return n, float(qv[i:i + nw].sum() / n), float(qv2[i:i + nw].sum() / n)
