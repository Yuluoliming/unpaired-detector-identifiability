# -*- coding: utf-8 -*-
"""Per-pair arrays for the differentiable chain of the network route (probe, sandbox seeds).

One kernel pass of the Z pool (zt_build_ref's pool and weights A x T x U, seed [20261129]) with the kernel's simulated
phi map switched OFF, theta = B (theta_ref with c = s = 0).  Every STRIDE-th pair whose two muons are valid and whose
mass at B lies in 76-106 GeV is kept, in the order (positive muon, negative muon), with everything the chain needs
to redo "correction -> pT -> mass" itself:
    r, c           the kernel's residual draw and its centre                         (per muon, float64)
    gpt, ptd       generator pT in float64, and the float32 copy the layer's formula uses
    eg, pg         generator eta, phi after the model's rotation and reflection (what the fields are functions of)
    er, cdphi      reconstructed eta of each muon and cos of the reconstructed opening angle in phi (for the mass)
    grp            the layer's |eta| group of each muon (0..3; 4 = not corrected)
    w, row         pair weight; index of the (eta+, phi+, eta-, phi-) bin
    m_off, m_on    the ENGINE's mass at B without the map and, from a second pass with the same draws, with the
                   kernel's map switched on: the chain's known answers
A pair's validity (both muons good, corrected pT > 3.5 GeV, |eta_rec| < 2.4) is decided at B and kept fixed.

usage: PHI_MODE=smoke|real python -B nc_extract.py -> D:/otus_program_data/probe_cache/phi_network_2026-12-03/z_chain.npz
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

NE, NP = 8, 12
STRIDE = int(os.environ.get("NC_STRIDE", "5"))       # 5: the pairs the network's chain uses; 1: every pair (file tag _s1)
CACHE = "D:/otus_program_data/probe_cache/phi_network_2026-12-03"
TAG = ("_smoke" if MODE == "smoke" else "") + ("" if STRIDE == 5 else "_s%d" % STRIDE)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import zt_build_ref as ZB
    import g3fit3_gpu as GG
    FE.layout("Z")
    t0 = time.time()
    pool, W, nf = ZB.build_pool()
    tb = np.array(ZB.TREF, float)
    tb[[2, 3, 8, 9]] = 0.0
    par = GG.G.par4(tb)
    dev, kern, S = GG.S["dev"], GG.S["kernel"], GG.S
    saved = kern.cmap.clone()
    keys = ("r_p", "r_n", "c_p", "c_n", "gpt_p", "gpt_n", "ptd_p", "ptd_n", "eg_p", "eg_n", "pg_p", "pg_n", "er_p", "er_n", "cdphi",
            "grp_p", "grp_n", "w", "row", "m_off", "zcell")
    keep = {k: [] for k in keys}
    masks = []
    wall = torch.as_tensor(np.ascontiguousarray(W["ATU"], dtype=np.float64), device=dev)
    idx_all = np.arange(int(pool["n"]), dtype=np.int64)
    try:
        # ---- pass 1: map off
        kern.cmap.zero_()
        Pd = GG.pool_to_device(pool)
        m = GG.make_model("Z", Pd, idx_all, [int(v) for v in ZB.SEED], n_rep=1, weights=None)
        off = 0
        with torch.no_grad():
            for ch in m["chunks"]:
                n = int(ch["n"])
                pos1 = ch["pos1"]
                b, mass, p1, p2 = GG.chunk_entries("Z", ch, par)
                g = GG.group4(ch["eta"])
                ptd = ch["pt"].to(torch.float64)
                r, c = ch["r"], ch["center"]
                pick = lambda name: torch.as_tensor(np.concatenate([np.asarray(par[name], dtype=np.float64), [0.0]]), device=dev)[g]
                x = ch["q"].to(torch.float64) * ptd / 45.0
                rp = torch.where(g < 4, c + (1.0 + pick("kappa")) * (r - c) + x * pick("d") + pick("a") - pick("eps") / ptd, r)
                good = (r > -1.5) & (rp > -1.0)
                ae = ch["eta_r"].abs()
                sel = good[:n] & good[n:] & (p1 > S["pt_min"]) & (p2 > S["pt_min"]) & (ae[:n] < S["eta_max"]) & (ae[n:] < S["eta_max"])
                sel &= (mass >= 76.0) & (mass < 106.0) & (((torch.arange(n, device=dev) + off) % STRIDE) == 0)
                masks.append(sel.clone())
                ie = torch.clamp(torch.floor((ch["eta_r"] + 2.4) / 0.6).to(torch.int64), 0, NE - 1)
                ph = ch["phi"].to(torch.float64)
                jg = torch.clamp(torch.floor((ph + np.pi) / (np.pi / 6.0)).to(torch.int64), 0, NP - 1)
                iep, ien = torch.where(pos1, ie[:n], ie[n:]), torch.where(pos1, ie[n:], ie[:n])
                jp, jn = ch["j"].to(torch.int64), torch.where(pos1, jg[n:], jg[:n])
                row = ((iep * NP + jp) * NE + ien) * NP + jn
                pn = lambda a: (torch.where(pos1, a[:n], a[n:])[sel], torch.where(pos1, a[n:], a[:n])[sel])
                vals = {}
                for nm, a in (("r", r), ("c", c), ("gpt", ch["gpt"].to(torch.float64)), ("ptd", ptd), ("eg", ch["eta"].to(torch.float64)),
                              ("pg", ph), ("er", ch["eta_r"].to(torch.float64)), ("grp", g.to(torch.float64))):
                    vals[nm + "_p"], vals[nm + "_n"] = pn(a)
                vals.update({"cdphi": ch["cdphi"][sel], "w": wall[off:off + n][sel], "row": row[sel].to(torch.float64),
                             "m_off": mass[sel], "zcell": (b >= 0)[sel].to(torch.float64)})
                for k in keys:
                    keep[k].append(vals[k].cpu().numpy())
                off += n
        GG.free(m)
        del Pd
        torch.cuda.empty_cache()
        # ---- pass 2: the kernel's map on, the same draws -> the engine's mass with the map, for the known answer
        kern.cmap.copy_(saved)
        Pd = GG.pool_to_device(pool)
        m = GG.make_model("Z", Pd, idx_all, [int(v) for v in ZB.SEED], n_rep=1, weights=None)
        m_on = []
        with torch.no_grad():
            for ch, sel in zip(m["chunks"], masks):
                _, mass, _, _ = GG.chunk_entries("Z", ch, par)
                m_on.append(mass[sel].cpu().numpy())
        GG.free(m)
    finally:
        kern.cmap.copy_(saved)
    out = {k: np.concatenate(v) for k, v in keep.items()}
    out["m_on"] = np.concatenate(m_on)
    for k in ("grp_p", "grp_n", "row"):
        out[k] = out[k].astype(np.int32)
    out["zcell"] = out["zcell"].astype(bool)
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, "z_chain%s.npz" % TAG)
    np.savez(path, stride=STRIDE, cmap=saved.cpu().numpy(), tb=tb, **{("par_" + k): np.asarray(v, dtype=np.float64) for k, v in par.items()}, **out)
    print("kept %d pairs (stride %d), %d inside the six Z cells; mass shift by the map: rms %.3f GeV ; %.0f s"
          % (out["w"].size, STRIDE, int(out["zcell"].sum()), float(np.sqrt(np.mean((out["m_on"] - out["m_off"]) ** 2))), time.time() - t0))
    with open(os.path.join(HERE, "nc_extract%s.json" % TAG), "w", encoding="utf-8") as f:
        json.dump({"n_kept": int(out["w"].size), "stride": STRIDE, "file": path, "wall_s": time.time() - t0}, f, indent=1)


if __name__ == "__main__":
    main()
