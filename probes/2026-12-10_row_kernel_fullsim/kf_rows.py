# -*- coding: utf-8 -*-
"""Rows of world F and of the kernel's own worlds, in the format of nd_data_Z*.npz (probe).  DESIGN.md, part B, piece 3.

World F (CPU): every pool pair with 77 <= m_reco < 105 GeV, mass and rows from the full simulation's reconstructed
muons (positive muon by the generated charge, which equals the reconstructed one in the pool), folds by event index
mod 10, weight 1.  No same-sign pairs, no bands.
Worlds K1..K<NREP> (GPU): the chain of seed r (nt_model.ChainT: direction term on, split on) at its truth, i.e. the
kernel's map as the field O; mass and row of every pair as the model computes them; the same read-in range.
The files go to CACHE/rows<TAG>/ together with a copy of nd_windows.npz (nd_step2.BlockD reads its data variants and
the windows from one folder; kf_run.py points it there).

KB4 (rows by two routes, world K1): the frozen-window sums "sum s" and "sum s x" per row from (a) the export of mass
and row per pair + nd_data.fill and (b) the block's own model sums at the truth of that chain agree to 1e-9 of the
row's sum.  Route (a) is filled WITHOUT the read-in range for this comparison (the block sums every pair of the cache,
76-106 GeV); the saved rows have the range, and what the range changes in the frozen-window sums is reported.

usage: [KF_SMOKE=1] [KF_SAMPLE=vt|all] python -B kf_rows.py [F] [K] -> CACHE/rows<TAG>/nd_data_Z_kf*.npz, kf_rows<TAG>.json
"""
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kf_common as C  # noqa: E402

NDIR = os.path.join(C.PROBES, "2026-12-03_network_step2_data")
sys.path.insert(0, NDIR)
import nd_data as D  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROWS = os.path.join(C.CACHE, "rows" + C.TAG)
READ = D.RES["Z"]["read"]
NF, NBIN = D.NF, D.NBIN


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def save(name, acc):
    np.savez_compressed(os.path.join(ROWS, "nd_data_Z_kf%s.npz" % name), os=acc, ss=np.zeros_like(acc), band=np.zeros((NF, NBIN, 2)))


def filled(hw, row, fold, m, cut=True):
    acc = np.zeros((NF, NBIN, 4, 8))
    k = ((m >= READ[0]) & (m < READ[1])) if cut else np.ones(m.size, dtype=bool)
    D.fill(acc, D.RES["Z"], hw, row[k], fold[k], m[k], 1.0)
    return acc, int(k.sum())


def world_f(pool, hw):
    n = int(pool["n"])
    pos1 = pool["q"][:n] > 0
    a = lambda k: pool[k][:n].astype(np.float64)
    b = lambda k: pool[k][n:].astype(np.float64)
    m = C.mass(a("rpt"), a("reta"), a("rphi"), b("rpt"), b("reta"), b("rphi"))
    pick = lambda k: (np.where(pos1, a(k), b(k)), np.where(pos1, b(k), a(k)))
    (ep, en), (fp, fn) = pick("reta"), pick("rphi")
    acc, npairs = filled(hw, D.row_of(ep, fp, en, fn), pool["event"] % NF, m)
    save("F", acc)
    return {"pairs_in_the_read_in_range": npairs, "sum_s_per_window": [float(acc[:, :, wi, 0].sum()) for wi in range(4)],
            "rows_with_100_or_more_in_the_frozen_window": int((acc[:, :, 0, 0].sum(axis=0) >= 100).sum())}


def worlds_k(pool, hw, rep):
    import torch
    sys.path.insert(0, os.path.join(C.PROBES, "2026-12-04_network_step2_direction_term"))
    import nt_model as M
    ND, S2 = M.ND, M.ND.S2
    assert abs(ND.C.M_MU - C.M_MU) < 1e-12, "the muon mass of kf_common differs from the chain's"
    maps = M.load_map()
    for r in range(1, C.NREP + 1):
        path = os.path.join(C.CACHE, "kf_chain%s_s%d.npz" % (C.TAG, r))
        ch = M.ChainT(path, maps, M.MAIN, True)
        ch.point("truth")
        ms = []
        with torch.no_grad():
            for a in range(0, ch.n, S2.CHUNK):
                sl = slice(a, min(a + S2.CHUNK, ch.n))
                ms.append(ch.mass(ch.vals_of("truth", sl), sl).cpu().numpy())
        m, row = np.concatenate(ms), ch.bin.cpu().numpy()
        fold = pool["event"][np.load(path)["pool_idx"]] % NF
        acc, npairs = filled(hw, row, fold, m)
        save("K%d" % r, acc)
        rep["K%d" % r] = {"pairs_in_the_read_in_range": npairs, "sum_s_per_window": [float(acc[:, :, wi, 0].sum()) for wi in range(4)]}
        if r == 1:                                               # KB4: against the block's own sums at the truth of this chain
            saved_here = ND.HERE
            ND.HERE = ROWS
            try:
                B = ND.BlockD("Z", chain=ch, var="_kfF")
            finally:
                ND.HERE = saved_here
            R = B.sums("truth")[0].cpu().numpy()
            acc0, _ = filled(hw, row, fold, m, cut=False)
            s0, s1 = acc0[:, :, 0, 0].sum(axis=0), acc0[:, :, 0, 1].sum(axis=0)
            h0 = 0.5 * (D.RES["Z"]["hi"] - D.RES["Z"]["lo"])
            scale = np.maximum(R[0], 1.0)
            d0, d1 = float(np.max(np.abs(s0 - R[0]) / scale)), float(np.max(np.abs(s1 - R[1]) / (scale * h0)))
            cut_effect = float(np.max(np.abs(acc[:, :, 0, 0].sum(axis=0) - s0) / scale))
            rep["KB4"] = {"largest_relative_difference_sum_s": d0, "largest_relative_difference_sum_s_x": d1, "pass": bool(max(d0, d1) < 1e-9),
                          "what_the_read_in_range_changes_in_sum_s": cut_effect}
            print("KB4: " + json.dumps(rep["KB4"]), flush=True)
            del B
        del ch
        torch.cuda.empty_cache()
        print("world K%d: %d pairs" % (r, npairs), flush=True)


def main():
    t0 = time.time()
    what = [a for a in sys.argv[1:] if a in ("F", "K")] or ["F", "K"]
    os.makedirs(ROWS, exist_ok=True)
    src, dst = os.path.join(NDIR, "nd_windows.npz"), os.path.join(ROWS, "nd_windows.npz")
    if not os.path.exists(dst):
        shutil.copyfile(src, dst)
    assert sha(src) == sha(dst), "the copy of nd_windows.npz differs from the original"
    hw = np.load(dst)["hw_Z"]
    pool = dict(np.load(os.path.join(C.CACHE, "kf_pool%s.npz" % C.TAG)))
    jpath = os.path.join(HERE, "kf_rows%s.json" % C.TAG)
    rep = json.load(open(jpath, encoding="utf-8")) if os.path.exists(jpath) else {}
    rep.update({"label": "probe; rows of world F and of the kernel's own worlds", "sample": C.SAMPLE, "smoke": C.SMOKE, "windows_sha256": sha(dst)})
    if "F" in what:
        rep["F"] = world_f(pool, hw)
        print("world F: " + json.dumps(rep["F"]), flush=True)
    if "K" in what:
        worlds_k(pool, hw, rep)
    rep["wall_s"] = time.time() - t0
    json.dump(rep, open(jpath, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
