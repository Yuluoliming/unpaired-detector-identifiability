# -*- coding: utf-8 -*-
"""Engine of the phi-binned sandbox (probe level, sandbox seeds; numbers not to be quoted).

The frozen text (PREREG_v1 sections 2 to 6, line 29) bins the statistics as
    Z: 6 cells x 12 phi x 4 classes,     J/psi: 12 cells x 12 phi (1 class),
phi = the reconstructed phi of the positive muon in twelve bins of pi/6, class = 2 x group(positive muon) +
group(negative muon), groups by the reconstructed |eta| (< 1.2 -> 0).  g3fit3_gpu.chunk_entries already returns that
fine index,  b = (row * N_PHI + j) * N_CLS + cls ;  the data-stage engines (zt_engine, jtc_engine) divide it away
(row = b // per).  This engine keeps it.  Everything else is theirs: one kernel evaluation of a block, then the
correction layer at every theta on the same smeared draws.

run(res, blocks, thetas, wkey, hist_ids, hist_edges) ->
    sums  {theta id: array (n_rows, 12, n_cls, 6)}   window only:  sum w, w x, w x^2, w q, w q^2, w^2
          x = mass - M0[res],  q = 1/pT(+) - 1/pT(-)  (corrected pT)
    hist  {theta id: array (n_rows, n_bins, 2)}      whole mass range:  sum w, sum w^2   (only for hist_ids)
rows: the Z cells (4, 8, 9, 13, 14, 19) or the twelve J/psi cells of the anchor grid, in the engines' order.
J/psi: the trigger steps (8, 13 GeV) are cut on the corrected pT, as jtc_engine's "after".
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-12-03_jpsi_step_after_kernel"))
import jsa_common as C  # noqa: E402  (sets sys.path for kbackend, g3fit3_gpu, ...)
import torch  # noqa: E402

M0 = {"Z": 91.1876, "J": 3.0969}
STEP_LO, STEP_HI = 8.0, 13.0
NS = 6
PRIORS = np.array([0.002, 0.15, 0.002, 0.002, 0.002, 0.003, 0.002, 0.15, 0.008, 0.008, 0.008, 0.003])
NAMES = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]


def layout(res):
    """(cells in row order, n_phi, n_cls) of the engine for this resonance."""
    import g3fit3_gpu as GG
    import kbackend as KB
    if "ready" not in C._GG:
        GG.setup()
        C._GG["ready"] = True
    f = GG.S["f"]
    cells = tuple(int(c) for c in (KB.BL.SETUP["Z"]["cells"] if res == "Z" else KB.BL.ALL_J))
    assert tuple(int(c) for c in f.RES[res]["cells"]) == cells, "the engine's row order is not the cell list"
    return cells, int(f.N_PHI), int(f.N_CLS[res])


def run(res, blocks, thetas, wkey, hist_ids=(), hist_edges=None, log=None):
    import g3fit3_gpu as GG
    import kbackend as KB
    cells, nphi, ncls = layout(res)
    s = KB.BL.SETUP[res]
    per, nrow, dev = nphi * ncls, len(cells), GG.S["dev"]
    lo_e, hi_e = float(s["edges"][0]), float(s["edges"][-1])
    w0_, w1_ = float(s["win"][0]), float(s["win"][1])
    # a theta is a 12-vector (two |eta| groups, repeated onto the engine's four) or already the engine's own form
    # {name: four values} (phi_four_groups.py)
    pars = {t: (v if isinstance(v, dict) else GG.G.par4(v)) for t, v in thetas.items()}
    acc = {t: torch.zeros(nrow * per, NS, dtype=torch.float64, device=dev) for t in thetas}
    hist_ids = tuple(hist_ids)
    if hist_ids:
        he = torch.as_tensor(np.ascontiguousarray(hist_edges, dtype=np.float64), device=dev)
        nb = int(he.numel() - 1)
        hacc = {t: torch.zeros(nrow * nb, 2, dtype=torch.float64, device=dev) for t in hist_ids}
    for bi, blk in enumerate(blocks):
        pool, extras, seedlist = blk[0], blk[1], blk[2]
        P = GG.pool_to_device(pool)
        n_pool = int(pool["n"])
        m = GG.make_model(res, P, np.arange(n_pool, dtype=np.int64), [int(v) for v in seedlist], n_rep=1, weights=None)
        wall = torch.as_tensor(np.ascontiguousarray(extras[wkey], dtype=np.float64), device=dev)
        off = 0
        with torch.no_grad():
            for ch in m["chunks"]:
                n = int(ch["n"])
                wch = wall[off:off + n]
                for t in thetas:
                    b, mass, p1, p2 = GG.chunk_entries(res, ch, pars[t])
                    ok = (b >= 0) & (mass >= lo_e) & (mass < hi_e)
                    if res == "J":
                        ok = ok & (torch.minimum(p1, p2) >= STEP_LO) & (torch.maximum(p1, p2) >= STEP_HI)
                    inwin = ok & (mass >= w0_) & (mass < w1_)
                    w = wch[inwin]
                    x = mass[inwin] - M0[res]
                    q = torch.where(ch["pos1"], 1.0 / p1 - 1.0 / p2, 1.0 / p2 - 1.0 / p1)[inwin]
                    cols = torch.stack([w, w * x, w * x * x, w * q, w * q * q, w * w], dim=1)
                    acc[t].index_add_(0, b[inwin], cols)
                    if t in hist_ids:
                        wk = wch[ok]
                        row = torch.div(b[ok], per, rounding_mode="floor")
                        ib = torch.clamp(torch.searchsorted(he, mass[ok].contiguous(), right=True) - 1, 0, nb - 1)
                        hacc[t].index_add_(0, row * nb + ib, torch.stack([wk, wk * wk], dim=1))
                off += n
        GG.free(m)
        del P, wall
        torch.cuda.empty_cache()
        if log:
            log(bi, n_pool)
    sums = {t: a.reshape(nrow, nphi, ncls, NS).cpu().numpy() for t, a in acc.items()}
    hist = {t: a.reshape(nrow, nb, 2).cpu().numpy() for t, a in hacc.items()} if hist_ids else {}
    return {"cells": cells, "sums": sums, "hist": hist}


def moments(a):
    """a[..., 6] -> dict of arrays: n (sum w), mean (GeV, absolute needs + M0), var, charge, q2, n_eff."""
    n = a[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        mx = a[..., 1] / n
        return {"n": n, "mx": mx, "var": a[..., 2] / n - mx * mx, "charge": a[..., 3] / n,
                "q2": a[..., 4] / n, "n_eff": n * n / a[..., 5]}
