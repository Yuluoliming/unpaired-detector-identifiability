# -*- coding: utf-8 -*-
"""Interval tables for psi(2S) and Upsilon(1S): the window and the two control bands, the same-sign
template's linear k fitted on them, and how much of the signal leaks into the control bands.

The layer's model per bin is  OS_i = (k0 + k1 x_i) * SS_i  with x = (m - m_res) / (half the window width).
Here the resonance's shape is not modelled: k is fitted on two stretches away from the peak, the residual
is taken as the signal, and the window is the central range holding 99% of it; the control bands are the
two adjacent bands of the same width.

usage: python -B probe.py        (CPU, a few minutes)
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"))
sys.stdout.reconfigure(encoding="utf-8")

from otus_fastsim.anchors import cells as grid   # noqa: E402

D = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets")
RES = {
    "psi2S": {"pole": 3.68610, "edges": np.arange(3.44, 3.9601, 0.005), "core": 0.10},
    "Ups1S": {"pole": 9.46030, "edges": np.arange(8.55, 10.5501, 0.02), "core": 0.30},
}
CELLS = [(ie, ip) for ie in range(4) for ip in range(1, 4)]


def stage_hist():
    out = {}
    for name, r in RES.items():
        out["os_" + name] = np.zeros((len(CELLS), r["edges"].size - 1))
        out["ss_" + name] = np.zeros((len(CELLS), r["edges"].size - 1))
    for folder, tag in (("dimuon_pairs_v1", "os"), ("dimuon_pairs_ss_v1", "ss")):
        for p in sorted(glob.glob(os.path.join(D, folder, "part-*.npz"))):
            with np.load(p) as d:
                m = np.asarray(d["m"], dtype=np.float64)
                nm = np.asarray(d["nMuon"])
                v = {k: np.asarray(d[k], dtype=np.float64) for k in ("pt1", "eta1", "pt2", "eta2")}
            a = grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])
            on = a["cell"] >= 0
            ieta, ipt = a["ieta"], a["ipt"]
            for j, c in enumerate(CELLS):
                sel = on & (ieta == c[0]) & (ipt == c[1])
                if not sel.any():
                    continue
                mm = m[sel]
                for name, r in RES.items():
                    e = r["edges"]
                    inside = (mm >= e[0]) & (mm < e[-1])
                    if inside.any():
                        out["%s_%s" % (tag, name)][j] += np.histogram(mm[inside], bins=e)[0]
    np.savez_compressed(os.path.join(HERE, "res_hist.npz"), **out)
    return out


def wls(A, y, w):
    M = (A * w[:, None]).T @ A
    b = (A * w[:, None]).T @ y
    cov = np.linalg.inv(M)
    u = cov @ b
    chi2 = float(np.sum(((y - A @ u) ** 2) * w))
    return u, cov, chi2


def fit_k(edges, os_h, ss_h, x, keep):
    c = 0.5 * (edges[1:] + edges[:-1])
    os_h, ss_h = os_h[keep], ss_h[keep]
    A = np.vstack([ss_h, x[keep] * ss_h]).T
    w = 1.0 / np.clip(os_h, 1.0, None)
    u, cov, chi2 = wls(A, os_h, w)
    return {"k0": float(u[0]), "k1": float(u[1]), "chi2": chi2, "ndf": int(keep.sum() - 2),
            "chi2_ndf": float(chi2 / max(keep.sum() - 2, 1)), "cov": cov.tolist()}


def analyse(name, os_h, ss_h, ncell):
    r = RES[name]
    e, pole, core = r["edges"], r["pole"], r["core"]
    c = 0.5 * (e[1:] + e[:-1])
    xw = c - pole
    wide = np.abs(xw) >= core
    wide_fit = fit_k(e, os_h, ss_h, xw, wide)
    k0, k1 = wide_fit["k0"], wide_fit["k1"]
    bg = (k0 + k1 * xw) * ss_h
    sig = os_h - bg
    tot = sig.sum()
    cum = np.cumsum(sig) / tot
    lo = c[np.searchsorted(cum, 0.005)]
    hi = c[np.searchsorted(cum, 0.995)]
    half = 0.5 * (hi - lo)
    band = (c >= lo) & (c <= hi)
    f_win = float(sig[band].sum() / tot)
    width = hi - lo
    clo = (c >= lo - width) & (c < lo)
    chi = (c > hi) & (c <= hi + width)
    # the layer's own k: fitted on the two control bands only
    ctrl_fit = fit_k(e, os_h, ss_h, (c - 0.5 * (lo + hi)) / (0.5 * width), clo | chi)
    return {"pole": pole, "window": [float(lo), float(hi)], "half_width": float(half),
            "control_low": [float(lo - width), float(lo)], "control_high": [float(hi), float(hi + width)],
            "signal_total": float(tot), "f_window": f_win,
            "f_control": float(sig[clo | chi].sum() / tot),
            "k_wide": wide_fit, "k_control_only": ctrl_fit,
            "bins_window": int(band.sum()), "bins_control": int((clo | chi).sum())}


def main():
    path = os.path.join(HERE, "res_hist.npz")
    h = dict(np.load(path)) if os.path.exists(path) else stage_hist()
    table = {}
    for name in RES:
        r = analyse(name, h["os_" + name].sum(axis=0), h["ss_" + name].sum(axis=0), 0)
        cells = []
        e, pole = RES[name]["edges"], RES[name]["pole"]
        c = 0.5 * (e[1:] + e[:-1])
        lo, hi = r["window"]
        width = hi - lo
        xin = (c - 0.5 * (lo + hi)) / (0.5 * width)
        band = (c >= lo) & (c <= hi)
        clo = (c >= lo - width) & (c < lo)
        chi = (c > hi) & (c <= hi + width)
        for j, cc in enumerate(CELLS):
            osj, ssj = h["os_" + name][j], h["ss_" + name][j]
            f = fit_k(e, osj, ssj, xin, clo | chi)
            sigw = float(np.sum(osj[band] - (f["k0"] + f["k1"] * xin[band]) * ssj[band]))
            cells.append({"cell": list(cc), "k0": f["k0"], "k1": f["k1"], "chi2_ndf": f["chi2_ndf"],
                          "ndf": f["ndf"], "os_window": float(osj[band].sum()),
                          "ss_window": float(ssj[band].sum()), "signal_window": sigw})
        r["cells"] = cells
        table[name] = r
        print("== %s  window %.4f-%.4f (half %.4f), controls %.4f-%.4f and %.4f-%.4f"
              % (name, lo, hi, 0.5 * (hi - lo), lo - width, lo, hi, hi + width))
        print("   signal total %.0f, f_window %.4f, f_control %.2e" % (r["signal_total"], r["f_window"], r["f_control"]))
        print("   k wide  k0 %.4f +- %.4f  k1 %+.4f +- %.4f  chi2/ndf %.2f (%d)"
              % (r["k_wide"]["k0"], np.sqrt(r["k_wide"]["cov"][0][0]), r["k_wide"]["k1"],
                 np.sqrt(r["k_wide"]["cov"][1][1]), r["k_wide"]["chi2_ndf"], r["k_wide"]["ndf"]))
        print("   k on the control bands only: k0 %.4f  k1 %+.4f  chi2/ndf %.2f (%d)"
              % (r["k_control_only"]["k0"], r["k_control_only"]["k1"],
                 r["k_control_only"]["chi2_ndf"], r["k_control_only"]["ndf"]))
        print("   per cell: ieta ipt  OS_window  SS_window  signal  k0  k1  chi2/ndf")
        for q in cells:
            print("     %d %d  %8.0f %8.0f %9.0f  %7.3f %+7.4f %5.2f"
                  % (q["cell"][0], q["cell"][1], q["os_window"], q["ss_window"], q["signal_window"],
                     q["k0"], q["k1"], q["chi2_ndf"]))
    json.dump(table, open(os.path.join(HERE, "res_windows.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
