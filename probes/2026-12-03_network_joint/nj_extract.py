# -*- coding: utf-8 -*-
"""Per-pair arrays of the J/psi model for the differentiable chain (probe, sandbox seeds; GPU).

The J/psi counterpart of probes/2026-12-03_network_chain/nc_extract.py, with the same keys so that nc_chain.Chain
reads the file unchanged.  Pool: the loose JPG2 pool with the v5 weights "w1" (jtc_build_ref / jtc_engine: N_HI hi
files + N_LO lo files, 5M-pair blocks, seed 20261204), one kernel pass per block with the kernel's simulated phi map
switched OFF, theta = B (theta_ref with c = s = 0).  A pair is kept when both muons are valid, the corrected pT pass
3.5 GeV, |eta_rec| < 2.4, the trigger steps are passed on the CORRECTED pT (softer >= 8, harder >= 13 GeV), its
weight is positive and its mass at B lies in 2.80-3.40 GeV.  All of this is decided at B and kept fixed: the fields
move a J/psi muon's pT by about 1e-3, 10 MeV at the 8 GeV step, against the 100 to 200 MeV by which the kernel's
own resolution spreads pairs across it.
A second pass with the same draws and the map switched on gives the engine's mass with the map (known answer).

usage: PHI_MODE=smoke|real python -B nj_extract.py -> D:/otus_program_data/probe_cache/phi_network_2026-12-03/j_chain.npz
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
MODE = os.environ.get("PHI_MODE", "smoke")
os.environ["JTC_MODE"] = MODE
for _p in (os.path.join(PROBES, "2026-12-03_phi_binning"), os.path.join(PROBES, "2026-12-03_tables_at_solution")):
    sys.path.insert(0, _p)
import fine_engine as FE  # noqa: E402
import torch  # noqa: E402

NE, NP = 8, 12
SMOKE = MODE == "smoke"
N_HI, N_LO = (3, 2) if SMOKE else (int(os.environ.get("NJ_HI", "40")), int(os.environ.get("NJ_LO", "10")))
MLO, MHI = 2.80, 3.40
CACHE = "D:/otus_program_data/probe_cache/phi_network_2026-12-03"
TAG = "_smoke" if SMOKE else ""


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import jtc_build_ref as JB
    import g3fit3_gpu as GG
    E, C = JB.E, JB.C
    FE.layout("J")
    t0 = time.time()
    rec5 = np.load(C.REC5)
    rec5 = {k: rec5[k] for k in rec5.files}
    files, hi, lo = JB.file_list(N_HI, N_LO)
    mult = JB.mult_for(hi, lo)
    seed = 20261299 if SMOKE else 20261204
    tb = np.array(JB.TREF, float)
    tb[[2, 3, 8, 9]] = 0.0
    par = GG.G.par4(tb)
    dev, kern, S = GG.S["dev"], GG.S["kernel"], GG.S
    saved = kern.cmap.clone()
    keys = ("r_p", "r_n", "c_p", "c_n", "gpt_p", "gpt_n", "ptd_p", "ptd_n", "eg_p", "eg_n", "pg_p", "pg_n", "er_p", "er_n", "cdphi",
            "grp_p", "grp_n", "w", "row", "m_off", "zcell")
    keep = {k: [] for k in keys}
    m_on = []
    n_pool_tot = 0
    pick = lambda name, g: torch.as_tensor(np.concatenate([np.asarray(par[name], dtype=np.float64), [0.0]]), device=dev)[g]
    try:
        for bi, (pool, extras, seedlist) in enumerate(E.blocks_from_files(files, rec5, (7.0, 12.0), 5_000_000, mult, seed)):
            n_pool = int(pool["n"])
            n_pool_tot += n_pool
            wall = torch.as_tensor(np.ascontiguousarray(extras["w1"], dtype=np.float64), device=dev)
            idx_all = np.arange(n_pool, dtype=np.int64)
            sl = [int(v) for v in seedlist]
            Pd = GG.pool_to_device(pool)
            masks = []
            # ---- pass 1: map off
            kern.cmap.zero_()
            m = GG.make_model("J", Pd, idx_all, sl, n_rep=1, weights=None)
            off = 0
            with torch.no_grad():
                for ch in m["chunks"]:
                    n = int(ch["n"])
                    pos1 = ch["pos1"]
                    b, mass, p1, p2 = GG.chunk_entries("J", ch, par)
                    g = GG.group4(ch["eta"])
                    ptd = ch["pt"].to(torch.float64)
                    r, c = ch["r"], ch["center"]
                    x = ch["q"].to(torch.float64) * ptd / 45.0
                    rp = torch.where(g < 4, c + (1.0 + pick("kappa", g)) * (r - c) + x * pick("d", g) + pick("a", g) - pick("eps", g) / ptd, r)
                    good = (r > -1.5) & (rp > -1.0)
                    ae = ch["eta_r"].abs()
                    wch = wall[off:off + n]
                    sel = good[:n] & good[n:] & (p1 > S["pt_min"]) & (p2 > S["pt_min"]) & (ae[:n] < S["eta_max"]) & (ae[n:] < S["eta_max"])
                    sel &= (torch.minimum(p1, p2) >= FE.STEP_LO) & (torch.maximum(p1, p2) >= FE.STEP_HI)
                    sel &= (mass >= MLO) & (mass < MHI) & (wch > 0)
                    masks.append(sel.clone())
                    ie = torch.clamp(torch.floor((ch["eta_r"] + 2.4) / 0.6).to(torch.int64), 0, NE - 1)
                    ph = ch["phi"].to(torch.float64)
                    jg = torch.clamp(torch.floor((ph + np.pi) / (np.pi / 6.0)).to(torch.int64), 0, NP - 1)
                    iep, ien = torch.where(pos1, ie[:n], ie[n:]), torch.where(pos1, ie[n:], ie[:n])
                    jp, jn = torch.where(pos1, jg[:n], jg[n:]), torch.where(pos1, jg[n:], jg[:n])
                    row = ((iep * NP + jp) * NE + ien) * NP + jn
                    pn = lambda a: (torch.where(pos1, a[:n], a[n:])[sel], torch.where(pos1, a[n:], a[:n])[sel])
                    vals = {}
                    for nm, a in (("r", r), ("c", c), ("gpt", ch["gpt"].to(torch.float64)), ("ptd", ptd), ("eg", ch["eta"].to(torch.float64)),
                                  ("pg", ph), ("er", ch["eta_r"].to(torch.float64)), ("grp", g.to(torch.float64))):
                        vals[nm + "_p"], vals[nm + "_n"] = pn(a)
                    vals.update({"cdphi": ch["cdphi"][sel], "w": wch[sel], "row": row[sel].to(torch.float64),
                                 "m_off": mass[sel], "zcell": (b >= 0)[sel].to(torch.float64)})
                    for k in keys:
                        keep[k].append(vals[k].cpu().numpy())
                    off += n
            GG.free(m)
            # ---- pass 2: the kernel's map on, the same draws
            kern.cmap.copy_(saved)
            m = GG.make_model("J", Pd, idx_all, sl, n_rep=1, weights=None)
            with torch.no_grad():
                for ch, sel in zip(m["chunks"], masks):
                    _, mass, _, _ = GG.chunk_entries("J", ch, par)
                    m_on.append(mass[sel].cpu().numpy())
            GG.free(m)
            del Pd, wall, masks
            torch.cuda.empty_cache()
            print("block %d: %d pool pairs, kept so far %d   (%.0f s)" % (bi, n_pool, int(sum(a.size for a in keep["w"])), time.time() - t0), flush=True)
    finally:
        kern.cmap.copy_(saved)
    out = {k: np.concatenate(v) for k, v in keep.items()}
    out["m_on"] = np.concatenate(m_on)
    for k in ("grp_p", "grp_n", "row"):
        out[k] = out[k].astype(np.int32)
    out["zcell"] = out["zcell"].astype(bool)
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, "j_chain%s.npz" % TAG)
    np.savez(path, stride=1, cmap=saved.cpu().numpy(), tb=tb, **{("par_" + k): np.asarray(v, dtype=np.float64) for k, v in par.items()}, **out)
    w = out["w"]
    print("kept %d of %d pool pairs (%d hi + %d lo files), %d inside the onia cells; sum w %.0f, effective %.0f; mass shift by the map: rms %.2f MeV ; %.0f s"
          % (w.size, n_pool_tot, len(hi), len(lo), int(out["zcell"].sum()), w.sum(), w.sum() ** 2 / np.sum(w * w),
             1e3 * float(np.sqrt(np.mean((out["m_on"] - out["m_off"]) ** 2))), time.time() - t0))
    with open(os.path.join(HERE, "nj_extract%s.json" % TAG), "w", encoding="utf-8") as f:
        json.dump({"n_kept": int(w.size), "n_pool": n_pool_tot, "n_hi": len(hi), "n_lo": len(lo), "sum_w": float(w.sum()),
                   "n_eff": float(w.sum() ** 2 / np.sum(w * w)), "file": path, "wall_s": time.time() - t0}, f, indent=1)


if __name__ == "__main__":
    main()
