# -*- coding: utf-8 -*-
"""The stretch function on the held-out resonances: model templates (probe; GPU, one line per process).

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.
Why: Ziqing's order of validation (2026-12-03): J/psi and Z train, psi(2S) and Upsilon(1S) are interpolated.  The
stretch function is fitted to the J/psi and Z spectra (sf_drive.py); here its table is put on the truth-level pairs
of every line and histogrammed exactly as the interpolation of 2026-12-04 did (ni_model.py: the same pools, weights,
blocks, kernel seeds, rows from the corrected pT, steps 8 / 13 GeV on the corrected pT of the onia, reconstructed
pair pT class x fine mass), so that the fits of ni_fit.py can be reused unchanged (sf_heldout_fit.py).

Variants
  K      the known answer: uniform slopes 1 + kappa of kbase3, its twelve parameters with c and s, no direction
         term.  This is the variant V1 of 2026-12-03 / 12-04 computed through the new engine.
  Kp     K times the pass weight (charmonium), = the stored V1p
  from SF_POINTS (json {name: {"lam": [...], "theta": [...]}}): the stretch table and the shifts of a point, c = s = 0,
         direction term on (driven by the stretched residual), the kernel's map on (the twelve-parameter engine).
         Charmonium: times the pass weight (J/psi: the map at the generated kinematics; psi(2S): its own table by
         reconstructed cell and sign of D), as on 2026-12-04.
Known answer KH1 (gates, per line): K (and Kp) equal the stored V1 (V1p) of
D:/otus_program_data/probe_cache/network_interpolation_2026-12-04/ni_<line>.npz, sums of w and of w^2: largest
|difference| below 1e-9 of the largest bin.
usage: SF_LINE=psi2S SF_POINTS=sf_heldout_points.json python -B sf_heldout_model.py
       -> D:/otus_program_data/probe_cache/stretch_function_2026-12-04/sf_<line>.npz, sf_heldout_model_<line>.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
LINE = os.environ.get("SF_LINE", "psi2S")
os.environ["HO_LINE"], os.environ["HO_MODE"] = LINE, "real"
for _k in ("HO_CENTRED", "HO_FIELD_EXTRA", "HO_MSCALE", "HO_SEED", "HO_NHI", "HO_NLO"):
    os.environ.pop(_k, None)
sys.path.insert(0, HERE)
import sf_core as C  # noqa: E402  (the twelve-parameter engines' paths)
DS = os.path.join(PROBES, "2026-12-03_decay_point_selection")
NIDIR = os.path.join(PROBES, "2026-12-04_network_interpolation")
for _p in (DS, os.path.join(PROBES, "2026-12-03_heldout_interpolation"), NIDIR):
    sys.path.insert(0, _p)
import ho_model as HM  # noqa: E402

torch, F64 = C.torch, C.F64
H, RES = HM.H, HM.RES
OLD = "D:/otus_program_data/probe_cache/network_interpolation_2026-12-04"
CACHE = "D:/otus_program_data/probe_cache/stretch_function_2026-12-04"
CHARM = LINE in ("Jpsi", "psi2S")
PASS_KIND = {"Jpsi": "map", "psi2S": "table"}.get(LINE)


def main():
    t0 = time.time()
    C.init()
    GG, TT = C.E["GG"], C.E["TT"]
    f, dev = GG.S["f"], GG.S["dev"]
    T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=F64, device=dev)
    cells = tuple(int(c) for c in f.RES[RES]["cells"])
    nrow = len(cells)
    per = int(f.N_PHI) * int(f.N_CLS[RES])
    ed = H.edges(HM.REG, fine=True)
    nf = ed.size - 1
    edt, pte = torch.as_tensor(ed, device=dev), torch.as_tensor(H.PTE, device=dev)
    pts = json.load(open(os.path.join(HERE, os.environ["SF_POINTS"]), encoding="utf-8"))
    th1 = np.array(HM.THETA1, float)
    par_k = dict(GG.G.par4(th1))
    par_k["kappa"] = np.zeros(4)
    V = {"K": (T(C.table_from(C.lam_uniform((th1[1], th1[7])))), par_k, False)}
    for name, v in pts.items():
        V[name] = (T(C.table_from(np.array(v["lam"], float))), GG.G.par4(C.theta_fixed(np.array(v["theta"], float))), True)
    names = list(V) + (["Kp"] if CHARM else [])
    hist = {v: torch.zeros(2, nrow, H.NPT, nf, dtype=F64, device=dev) for v in names}
    is_onia = RES == "J"
    if PASS_KIND == "table":
        tb = json.load(open(os.path.join(NIDIR, "ni_pass_table.json"), encoding="utf-8"))
        rr = tb["resonances"][LINE]
        tab = torch.ones(2, nrow + 1, dtype=F64, device=dev)                 # the last column serves row = -1
        for k, c in enumerate(tb["cells"]):
            if c in cells:
                tab[0, cells.index(c)], tab[1, cells.index(c)] = rr["used_D_negative_by_cell"][k], rr["used_D_positive_by_cell"][k]

    def fill(h, b, mass, p1, p2, cd, w):
        ok = (b >= 0) & (mass >= float(ed[0])) & (mass < float(ed[-1]))
        if is_onia:
            ok = ok & (torch.minimum(p1, p2) >= HM.STEPS[0]) & (torch.maximum(p1, p2) >= HM.STEPS[1])
        ptp = torch.sqrt(torch.clamp(p1 * p1 + p2 * p2 + 2.0 * p1 * p2 * cd, min=0.0))
        ipt = torch.clamp(torch.searchsorted(pte, ptp.contiguous(), right=True) - 1, 0, H.NPT - 1)
        im = torch.clamp(torch.searchsorted(edt, mass.contiguous(), right=True) - 1, 0, nf - 1)
        flat = ((b * H.NPT + ipt) * nf + im)[ok]
        ww = w[ok]
        h[0].view(-1).index_add_(0, flat, ww)
        h[1].view(-1).index_add_(0, flat, ww * ww)

    sums = {"w": 0.0, "pairs": 0}
    for bi, (pool, wv, seedl) in enumerate(HM.blocks()):
        sums["w"] += float(np.sum(wv))
        sums["pairs"] += int(pool["n"])
        Pd = GG.pool_to_device(pool)
        wall = T(wv)
        m = GG.make_model(RES, Pd, np.arange(int(pool["n"]), dtype=np.int64), [int(s) for s in seedl], n_rep=1, weights=None)
        off = 0
        with torch.no_grad():
            for ch in m["chunks"]:
                n = int(ch["n"])
                w = wall[off:off + n]
                sl = C.slim(ch)
                eps = dpos = None
                if PASS_KIND == "map":
                    eps = TT.pass_weight(ch)
                elif PASS_KIND == "table":
                    dpos = torch.as_tensor((sl["pre"]["d_gen"] >= 0).astype(np.int64), device=dev)
                for name, (tabv, par, term) in V.items():
                    bb, mass, p1, p2, cd = C.entries(RES, ch, sl, tabv, par, term=term, with_cd=True)
                    b = torch.div(bb, per, rounding_mode="floor")
                    pw = None if not CHARM else (eps if PASS_KIND == "map" else tab[dpos, b])
                    if name == "K":
                        fill(hist["K"], b, mass, p1, p2, cd, w)
                        if CHARM:
                            fill(hist["Kp"], b, mass, p1, p2, cd, w * pw)
                    else:
                        fill(hist[name], b, mass, p1, p2, cd, w if pw is None else w * pw)
                off += n
                del sl
        GG.free(m)
        TT.STATE["last"] = None
        del Pd, wall
        torch.cuda.empty_cache()
        C.tl("%s block %d, %d pairs, %.0f s" % (LINE, bi, pool["n"], time.time() - t0))
    os.makedirs(CACHE, exist_ok=True)
    hn = {v: hist[v].cpu().numpy() for v in names}
    np.savez_compressed(os.path.join(CACHE, "sf_%s.npz" % LINE), cells=np.array(cells), edges=ed, ptedges=H.PTE, variants=np.array(names), **hn)
    z0 = np.load(os.path.join(OLD, "ni_%s.npz" % LINE))
    rel = {a: [float(np.abs(hn[a][k] - z0[b][k]).max() / z0[b][k].max()) for k in (0, 1)] for a, b in ([("K", "V1")] + ([("Kp", "V1p")] if CHARM else []))}
    kh1 = {"largest_difference_over_largest_bin_w_and_w2": rel, "pass": bool(max(max(r) for r in rel.values()) < 1e-9)}
    out = {"label": "probe; templates of the held-out lines with the stretch function", "line": LINE, "cells": list(cells), "variants": names,
           "KH1": kh1, "pairs": sums["pairs"], "weight_sum": sums["w"], "wall_s": time.time() - t0, "totals": {v: float(hn[v][0].sum()) for v in names}}
    json.dump(out, open(os.path.join(HERE, "sf_heldout_model_%s.json" % LINE), "w", encoding="utf-8"), indent=1)
    C.tl("KH1 %s: %s" % (LINE, json.dumps(kh1)))
    if not kh1["pass"]:
        raise SystemExit("KNOWN ANSWER FAILED: stop.")


if __name__ == "__main__":
    main()
