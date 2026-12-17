# -*- coding: utf-8 -*-
"""The window bin by bin: does the data's shape want a wider core, or more flat component?

Model histograms: probes/2026-12-03_jpsi_model_histograms/jmh_hist.json (a subagent's kernel passes run AT each
theta): theta_A = kbase2 (kappa_g0 0.143, kappa_g1 0.148), theta_B = the solution with 12 per cent more window
background (kappa_g0 0.089, kappa_g1 0.123).  Data: the layer's cache (opposite-sign and same-sign counts per
10 MeV bin).  Per cell and per shape, over the 30 window bins, two free amplitudes by weighted least squares:

    d_i = N * h_i / sum(h) + b * k(x_i) * ss_i ,     k(x) = k0 + k1 x  from kbase2 (the control bins' line),
    variance  d_i + rho_c k(x_i)^2 ss_i + (N / sum h)^2 * h2_i   (data, template, model sample).

b = 1 means the control bins' background; N is free, so only the SHAPE inside the window is tested.
Probe, sandbox.

Written before the run (2026-12-03):
  S1 (0.6)  cell 3, shape A: b is between 1.2 and 1.8.
  S2 (0.5)  shape B is preferred (lower chi2) in cell 3 and shape A in cells 7 and 8.
  S3 (0.6)  chi2 over the 30 bins exceeds 100 in every cell for both shapes.
usage: python -B binned_shape.py -> binned_shape.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_fit_v2"))
import fitv2 as F  # noqa: E402

KF, RES, MC = F.KF, F.RES, F.MC
J = RES[1]
H = json.load(open(os.path.join(PROBES, "2026-12-03_jpsi_model_histograms", "jmh_hist.json"), encoding="utf-8"))
cache = np.load(os.path.join(PROBES, "2026-11-29_background_layer", "cache.npz"))
edges = np.array(H["edges10"], float)
cen = 0.5 * (edges[1:] + edges[:-1])
x = (cen - 3.0969) / (0.5 * (edges[-1] - edges[0]))
win = (cen > 2.95) & (cen < 3.25)
kb = json.load(open(os.path.join(PROBES, "2026-12-03_fit_v2", "kbase2.json"), encoding="utf-8"))
ctx = F.new_context()
theta, Lr, per = KF.unpack(F.KB.block_par(np.array(kb["par"], float), J), J)
out = {"cells": {}, "bin_centres": cen[win].tolist()}
print("cell  shape   N_fit/N_m    b +- err      chi2/28    | residual pattern: peak (5 bins)  shoulders  edges")
for k, c in enumerate(KF.CELLS[J]):
    rec = ctx[J]["recs"][k]
    d, ss = cache["os_J"][k][0][win], cache["ss_J"][k][0][win]
    assert abs(d.sum() - ctx[J]["data"][c]["n_tot"]) < 0.5
    N_m, N_c, k0, k1 = per[c]
    kx = k0 + k1 * x[win]
    rho = MC.RHO[id(rec)]
    res = {}
    for tag in ("theta_A", "theta_B"):
        h, h2 = np.array(H["out"][tag][str(c)]["h10_w"], float), np.array(H["out"][tag][str(c)]["h10_w2"], float)
        tot = h.sum()
        s_i, b_i = h[win] / tot, kx * ss
        N, b = N_m, 1.0
        for _ in range(4):
            var = np.maximum(d, 1.0) + rho * (b * kx) ** 2 * ss + (N / tot) ** 2 * h2[win]
            A = np.stack([s_i, b_i], axis=1) / np.sqrt(var)[:, None]
            p, *_ = np.linalg.lstsq(A, d / np.sqrt(var), rcond=None)
            N, b = p
        cov = np.linalg.inv(A.T @ A)
        r = (d - (N * s_i + b * b_i)) / np.sqrt(var)
        i0 = int(np.argmax(d))
        peak = r[max(i0 - 2, 0):i0 + 3].mean()
        sh = np.r_[r[max(i0 - 6, 0):max(i0 - 2, 0)], r[i0 + 3:i0 + 7]].mean()
        ed = np.r_[r[:4], r[-4:]].mean()
        res[tag] = {"N": float(N), "N_over_Nm": float(N / N_m), "b": float(b), "b_err": float(np.sqrt(cov[1, 1])),
                    "chi2": float(r @ r), "resid": r.tolist(), "data": d.tolist(), "bkg_unit": b_i.tolist(),
                    "sig_unit": s_i.tolist(), "peak": float(peak), "shoulders": float(sh), "edges": float(ed)}
        print("J %2d  %s  %8.4f   %6.3f +- %.3f   %7.1f    |  %+6.2f   %+6.2f   %+6.2f"
              % (c, tag[-1], N / N_m, b, np.sqrt(cov[1, 1]), r @ r, peak, sh, ed), flush=True)
    out["cells"][str(c)] = res
g = lambda c, t, q: out["cells"][str(c)][t][q]
out["tests"] = {"S1": bool(1.2 <= g(3, "theta_A", "b") <= 1.8),
                "S2": bool(g(3, "theta_B", "chi2") < g(3, "theta_A", "chi2") and g(7, "theta_A", "chi2") < g(7, "theta_B", "chi2")
                           and g(8, "theta_A", "chi2") < g(8, "theta_B", "chi2")),
                "S3": bool(all(g(c, t, "chi2") > 100 for c in KF.CELLS[J] for t in ("theta_A", "theta_B")))}
print(out["tests"])
json.dump(out, open(os.path.join(HERE, "binned_shape.json"), "w", encoding="utf-8"), indent=1)
