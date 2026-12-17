# -*- coding: utf-8 -*-
"""Model side of the per-muon map probe: Z window sums in bins of (eta+, phi+, eta-, phi-)  (probe, sandbox seeds).

Bins: signed reconstructed eta of each muon in eight bins of 0.6 over (-2.4, 2.4); phi of each muon in twelve bins of
pi/6 (the positive muon's reconstructed phi, as the frozen text; the negative muon's generator phi after the model's
rotation: the kernel does not keep its reconstructed phi, and the two differ by milliradians).  Index
    ((ieta+ * 12 + j+) * 8 + ieta-) * 12 + j- .
Pool, weights (A x T x U), seed and selection are those of the tables at the solution (zt_build_ref.py): pairs in the
six Z cells of the anchor grid, window 81-101 GeV.  One kernel evaluation, the correction layer at every theta.

Passes:
  with the kernel's map    B (theta_ref with c = s = 0);  B +- 2e-4 on a_g0 and a_g1 together (the response of a row to
                           a uniform shift of every muon's residual);  B +- 10 percent of the prior on each c, s of the
                           two groups;  the engine's own four-group form with +- steps on each c, s of the four groups
  with the map set to zero B0 = B (what the model's rows would be without the simulation's phi map);
                           B0b / B0e = B with the map set to zero only for |eta| < 1.2 / only for |eta| >= 1.2
Sums per bin (window only): sum w, w x, w x^2, w q, w q^2, w^2, w pT(+), w pT(-);  x = m - 91.1876; the last two with
the generator pT (added for run 2 of map_analyse.py: the charge-odd part of the map scales with pT / 45).

Known answer KM1 (written before the run): the sums at B added over the 9216 bins equal, cell-summed, the sums of
../2026-12-03_phi_binning/phi_model_Z.npz at B added over its cells, phi bins and classes, to 1e-9 relative
(same pool, same draws, same theta: only the binning differs).
usage: PHI_MODE=smoke|real python -B map_model.py -> map_model_Z.npz, map_model.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
MODE = os.environ.get("PHI_MODE", "smoke")
os.environ["ZT_MODE"] = MODE
for _p in (os.path.join(PROBES, "2026-12-03_phi_binning"), os.path.join(PROBES, "2026-12-03_tables_at_solution")):
    sys.path.insert(0, _p)
import fine_engine as FE  # noqa: E402
import torch  # noqa: E402

TAG = "_smoke" if MODE == "smoke" else ""
NE, NP = 8, 12
NBIN = NE * NP * NE * NP
NSM = 8          # fine_engine's six sums, then sum w pT(+) and sum w pT(-) with the GENERATOR pT (what the layer's pT / 45 uses)
P = FE.PRIORS
CS = (2, 3, 8, 9)
H_A = 2e-4
STEP4 = {"c": (2e-4, 2e-4, 8e-4, 8e-4), "s": (2e-4, 2e-4, 8e-4, 8e-4)}


def run(pool, W, seedlist, thetas, map_scale=1.0, zero_rows=None):
    import g3fit3_gpu as GG
    import kbackend as KB
    FE.layout("Z")
    s = KB.BL.SETUP["Z"]
    dev = GG.S["dev"]
    kern = GG.S["kernel"]
    saved = kern.cmap.clone()
    if map_scale != 1.0:
        kern.cmap.mul_(map_scale)
    if zero_rows is not None:          # switch the map off in some of its 48 eta rows only
        kern.cmap[torch.as_tensor(np.asarray(zero_rows, dtype=np.int64), device=dev)] = 0.0
    try:
        pars = {t: (v if isinstance(v, dict) else GG.G.par4(v)) for t, v in thetas.items()}
        acc = {t: torch.zeros(NBIN, NSM, dtype=torch.float64, device=dev) for t in thetas}
        Pd = GG.pool_to_device(pool)
        m = GG.make_model("Z", Pd, np.arange(int(pool["n"]), dtype=np.int64), [int(v) for v in seedlist], n_rep=1, weights=None)
        wall = torch.as_tensor(np.ascontiguousarray(W["ATU"], dtype=np.float64), device=dev)
        off = 0
        with torch.no_grad():
            for ch in m["chunks"]:
                n = int(ch["n"])
                pos1 = ch["pos1"]
                ie = torch.clamp(torch.floor((ch["eta_r"] + 2.4) / 0.6).to(torch.int64), 0, NE - 1)
                jg = torch.clamp(torch.floor((ch["phi"].to(torch.float64) + np.pi) / (np.pi / 6.0)).to(torch.int64), 0, NP - 1)
                iep, ien = torch.where(pos1, ie[:n], ie[n:]), torch.where(pos1, ie[n:], ie[:n])
                jp, jn = ch["j"].to(torch.int64), torch.where(pos1, jg[n:], jg[:n])
                idx = ((iep * NP + jp) * NE + ien) * NP + jn
                gp = ch["gpt"].to(torch.float64)
                gpp, gpn = torch.where(pos1, gp[:n], gp[n:]), torch.where(pos1, gp[n:], gp[:n])
                wch = wall[off:off + n]
                for t in thetas:
                    b, mass, p1, p2 = GG.chunk_entries("Z", ch, pars[t])
                    sel = (b >= 0) & (mass >= float(s["win"][0])) & (mass < float(s["win"][1]))
                    w = wch[sel]
                    x = mass[sel] - FE.M0["Z"]
                    q = torch.where(pos1, 1.0 / p1 - 1.0 / p2, 1.0 / p2 - 1.0 / p1)[sel]
                    acc[t].index_add_(0, idx[sel], torch.stack([w, w * x, w * x * x, w * q, w * q * q, w * w, w * gpp[sel], w * gpn[sel]], dim=1))
                off += n
        GG.free(m)
        del Pd, wall
        torch.cuda.empty_cache()
    finally:
        kern.cmap.copy_(saved)
    return {t: a.reshape(NE, NP, NE, NP, NSM).cpu().numpy() for t, a in acc.items()}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import zt_build_ref as ZB
    import g3fit3_gpu as GG
    FE.layout("Z")
    t0 = time.time()
    pool, W, nf = ZB.build_pool()
    tb = np.array(ZB.TREF, float)
    tb[list(CS)] = 0.0
    th = {"B": tb.copy()}
    for sg, ss in ((1, "+"), (-1, "-")):
        t = tb.copy()
        t[0] += sg * H_A
        t[6] += sg * H_A
        th["a" + ss] = t
        for k in CS:
            t = tb.copy()
            t[k] += sg * 0.10 * P[k]
            th["f%d%s" % (k, ss)] = t
    base4 = {k: np.array(v, float) for k, v in GG.G.par4(tb).items()}
    for nm in ("c", "s"):
        for g in range(4):
            for sg, ss in ((1, "+"), (-1, "-")):
                d = {k: v.copy() for k, v in base4.items()}
                d[nm][g] += sg * STEP4[nm][g]
                th["%s%d%s" % (nm, g, ss)] = d
    out = run(pool, W, ZB.SEED, th)
    print("with the map: %d pairs, %d thetas, %.0f s" % (pool["n"], len(th), time.time() - t0), flush=True)
    out["B0"] = run(pool, W, ZB.SEED, {"B0": tb.copy()}, map_scale=0.0)["B0"]
    print("without the map: %.0f s" % (time.time() - t0), flush=True)
    eta_c = -2.4 + (np.arange(48) + 0.5) * 0.1
    out["B0b"] = run(pool, W, ZB.SEED, {"B0b": tb.copy()}, zero_rows=np.flatnonzero(np.abs(eta_c) < 1.2))["B0b"]
    out["B0e"] = run(pool, W, ZB.SEED, {"B0e": tb.copy()}, zero_rows=np.flatnonzero(np.abs(eta_c) >= 1.2))["B0e"]
    print("map off inside |eta| 1.2 only, and beyond only: %.0f s" % (time.time() - t0), flush=True)
    ref = np.load(os.path.join(PROBES, "2026-12-03_phi_binning", "phi_model_Z%s.npz" % TAG))
    refB = ref["sums"][[str(t) for t in ref["ids"]].index("B")].sum(axis=(0, 1, 2))
    mine = out["B"].sum(axis=(0, 1, 2, 3))[:6]
    km1 = float(np.max(np.abs(mine / refB - 1.0)))
    dmap = float(np.max(np.abs(out["B0"][..., 0].sum() / out["B"][..., 0].sum() - 1.0)))
    print("KM1 %.1e ; window weight without the map / with: 1 %+.1e" % (km1, out["B0"][..., 0].sum() / out["B"][..., 0].sum() - 1.0))
    ids = sorted(out)
    np.savez(os.path.join(HERE, "map_model_Z%s.npz" % TAG), ids=np.array(ids), sums=np.stack([out[t] for t in ids]),
             h_a=H_A, tb=tb, step4_c=np.array(STEP4["c"]), prior=P)
    with open(os.path.join(HERE, "map_model%s.json" % TAG), "w", encoding="utf-8") as f:
        json.dump({"mode": MODE, "KM1": km1, "KM1_pass": bool(km1 < 1e-9), "n_pairs": int(pool["n"]), "seed": [int(v) for v in ZB.SEED],
                   "ids": ids, "wall_s": time.time() - t0, "window_weight_change_without_map": dmap}, f, indent=1)


if __name__ == "__main__":
    main()
