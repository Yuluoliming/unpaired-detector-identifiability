# -*- coding: utf-8 -*-
"""The data side of the phi-binned sandbox: the data's sums per (cell, phi bin, class) (probe level).

Selection: exactly bg_layer.data_hists (the data-stage fit's): nMuon == 2, the mass range of the layer, the anchor
grid's cell from the two muons' pT and eta, and for J/psi the trigger steps (softer >= 8, harder >= 13 GeV).  Added
here: the phi bin of the POSITIVE muon (twelve bins of pi/6, the frozen text's rule 3) and, for Z, the class
2 x group(positive) + group(negative), group = |eta| >= 1.2 (rule 4).

Same-sign pairs have no positive muon.  Each same-sign pair is entered under two roles, once with muon 1 in the
role of the positive muon and once with muon 2; the two roles are stored separately with unit weights (leading axis
of the ss arrays), so a user can take one role (clean Poisson counts) or the average of the two (a choice of this
sandbox; nothing in the frozen text covers it).

Arrays (cell, phi, class, feature):
  os_win   n, sum x, x^2, x^3, x^4, q, q^2       x = m - m_res,  q = 1/pT(+) - 1/pT(-)
  ss_win   (role, cell, phi, class, feature)  n, sum x, x^2, x^3, x^4
  os_ctrl, ss_ctrl   counts in the low and the high control band (ss with the leading role axis)
J/psi also: hist_os, hist_ss (cell, 950): 1 MeV mass histograms over 2.60-3.55 for the kappa scan.

Known answer KA3 (written before the run): added over phi and class, the window's n, sum x, sum x^2, sum q and the
control bands' counts equal bg_layer's cache.npz (os_*, ss_*) to 1e-9 relative; the J/psi 1 MeV histograms rebinned
by ten equal cache.npz's count rows exactly.
usage: python -B phi_data.py -> phi_data.npz, phi_data.json
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BGL = os.path.join(ROOT, "probes", "2026-11-29_background_layer")
for _p in (BGL, os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")
import bg_layer as BL  # noqa: E402

NPHI = 12
NCLS = {"Z": 4, "J": 1}
HEDGES = np.round(np.arange(2.60, 3.55 + 5e-4, 0.001), 3)


def phibin(phi):
    return np.clip(np.floor((phi.astype(np.float64) + np.pi) / (2.0 * np.pi / NPHI)).astype(np.int64), 0, NPHI - 1)


def main():
    from otus_fastsim.anchors import cells as grid
    t0 = time.time()
    out = {}
    for res in ("Z", "J"):
        n = len(BL.SETUP[res]["cells"])
        out["os_win_" + res] = np.zeros((n, NPHI, NCLS[res], 7))
        out["ss_win_" + res] = np.zeros((2, n, NPHI, NCLS[res], 5))
        out["os_ctrl_" + res] = np.zeros((n, NPHI, NCLS[res], 2))
        out["ss_ctrl_" + res] = np.zeros((2, n, NPHI, NCLS[res], 2))
    nb = HEDGES.size - 1
    out["hist_os_J"] = np.zeros((len(BL.SETUP["J"]["cells"]), nb))
    out["hist_ss_J"] = np.zeros((len(BL.SETUP["J"]["cells"]), nb))
    for folder, ss in (("dimuon_pairs_v1", False), ("dimuon_pairs_ss_v1", True)):
        for p in sorted(glob.glob(os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", folder, "part-*.npz"))):
            with np.load(p) as d:
                m_all = np.asarray(d["m"], dtype=np.float64)
                two = np.asarray(d["nMuon"]) == 2
                cols = {k: np.asarray(d[k]) for k in ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1")}
            for res in ("Z", "J"):
                s = BL.SETUP[res]
                e, cells = s["edges"], s["cells"]
                keep = two & (m_all >= e[0]) & (m_all < e[-1])
                v = {k: a[keep].astype(np.float64) for k, a in cols.items()}
                m = m_all[keep]
                if s["steps"] is not None:
                    ok = (np.minimum(v["pt1"], v["pt2"]) >= s["steps"][0]) & (np.maximum(v["pt1"], v["pt2"]) >= s["steps"][1])
                    v, m = {k: y[ok] for k, y in v.items()}, m[ok]
                cell = np.asarray(grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])["cell"])
                ci = np.full(cell.size, -1, dtype=np.int64)
                for j, c in enumerate(cells):
                    ci[cell == c] = j
                k = ci >= 0
                v, m, ci = {kk: y[k] for kk, y in v.items()}, m[k], ci[k]
                x = m - BL.MRES[res]
                inwin = (m >= s["win"][0]) & (m < s["win"][1])
                lo = (m >= s["ctrl"][0][0]) & (m < s["ctrl"][0][1])
                hi = (m >= s["ctrl"][1][0]) & (m < s["ctrl"][1][1])
                g1, g2 = (np.abs(v["eta1"]) >= 1.2).astype(np.int64), (np.abs(v["eta2"]) >= 1.2).astype(np.int64)
                j1, j2 = phibin(v["phi1"]), phibin(v["phi2"])
                ncl, ncell = NCLS[res], len(cells)
                size = ncell * NPHI * ncl
                shape = (ncell, NPHI, ncl)
                if ss:
                    roles = ((j1, 2 * g1 + g2), (j2, 2 * g2 + g1))
                else:
                    pos1 = v["q1"] > 0
                    roles = ((np.where(pos1, j1, j2), np.where(pos1, 2 * g1 + g2, 2 * g2 + g1)),)
                    i1, i2 = 1.0 / v["pt1"], 1.0 / v["pt2"]
                    q = np.where(pos1, i1 - i2, i2 - i1)
                for role, (jj, cl) in enumerate(roles):
                    cl = cl if ncl > 1 else np.zeros_like(cl)
                    idx = (ci * NPHI + jj) * ncl + cl
                    bc = lambda sel, w=None: np.bincount(idx[sel], weights=None if w is None else w[sel], minlength=size).reshape(shape)
                    feats = [None, x, x ** 2, x ** 3, x ** 4] + ([] if ss else [q, q * q])
                    tgt = out["ss_win_" + res][role] if ss else out["os_win_" + res]
                    for a, w in enumerate(feats):
                        tgt[..., a] += bc(inwin, w)
                    ct = out["ss_ctrl_" + res][role] if ss else out["os_ctrl_" + res]
                    ct[..., 0] += bc(lo)
                    ct[..., 1] += bc(hi)
                if res == "J":
                    ib = np.clip(np.searchsorted(HEDGES, m, side="right") - 1, 0, nb - 1)
                    out["hist_ss_J" if ss else "hist_os_J"] += np.bincount(ci * nb + ib, minlength=ncell * nb).reshape(ncell, nb)
            print("%s %s  %.0f s" % (folder, os.path.basename(p), time.time() - t0), flush=True)
    # ---- KA3 against the layer's cache
    cache = np.load(os.path.join(BGL, "cache.npz"))
    ka = {}
    for res in ("Z", "J"):
        _, win, lo, hi, _ = BL.masks(res)
        osh, ssh = cache["os_" + res], cache["ss_" + res]
        mine_os = out["os_win_" + res].sum(axis=(1, 2))
        rel = lambda a, b: float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))
        ka[res] = {"os_n": rel(mine_os[:, 0], osh[:, 0, win].sum(1)), "os_x": rel(mine_os[:, 1], osh[:, 1, win].sum(1)),
                   "os_x2": rel(mine_os[:, 2], osh[:, 2, win].sum(1)), "os_q": rel(mine_os[:, 5], osh[:, 5, win].sum(1)),
                   "os_ctrl_lo": rel(out["os_ctrl_" + res].sum(axis=(1, 2))[:, 0], osh[:, 0, lo].sum(1)),
                   "os_ctrl_hi": rel(out["os_ctrl_" + res].sum(axis=(1, 2))[:, 1], osh[:, 0, hi].sum(1))}
        for role in (0, 1):
            mine_ss = out["ss_win_" + res][role].sum(axis=(1, 2))
            ctrl_ss = out["ss_ctrl_" + res][role].sum(axis=(1, 2))
            ka[res].update({"ss%d_n" % role: rel(mine_ss[:, 0], ssh[:, 0, win].sum(1)),
                            "ss%d_x2" % role: rel(mine_ss[:, 2], ssh[:, 2, win].sum(1)),
                            "ss%d_ctrl_lo" % role: rel(ctrl_ss[:, 0], ssh[:, 0, lo].sum(1)),
                            "ss%d_ctrl_hi" % role: rel(ctrl_ss[:, 1], ssh[:, 0, hi].sum(1))})
    ka["J"]["hist_os"] = float(np.max(np.abs(out["hist_os_J"].reshape(-1, 95, 10).sum(2) - cache["os_J"][:, 0, :])))
    ka["J"]["hist_ss"] = float(np.max(np.abs(out["hist_ss_J"].reshape(-1, 95, 10).sum(2) - cache["ss_J"][:, 0, :])))
    passed = all(v < 1e-9 for r in ka.values() for v in r.values())
    print("KA3", json.dumps(ka), "->", passed, flush=True)
    np.savez(os.path.join(HERE, "phi_data.npz"), hist_edges=HEDGES, cells_Z=np.array(BL.SETUP["Z"]["cells"]),
             cells_J=np.array(BL.SETUP["J"]["cells"]), **out)
    with open(os.path.join(HERE, "phi_data.json"), "w", encoding="utf-8") as f:
        json.dump({"KA3": ka, "KA3_pass": bool(passed), "wall_s": time.time() - t0,
                   "window_pairs": {r: out["os_win_" + r][..., 0].sum(axis=(1, 2)).tolist() for r in ("Z", "J")}}, f, indent=1)


if __name__ == "__main__":
    main()
