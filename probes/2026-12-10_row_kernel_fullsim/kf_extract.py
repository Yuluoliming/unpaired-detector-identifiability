# -*- coding: utf-8 -*-
"""Kernel passes of the full-simulation pool: one cache per seed (probe; GPU).  See DESIGN.md, part B, piece 2.

probes/2026-12-03_network_chain/nc_extract.py with three changes:
  * the pool is kf_pool<TAG>.npz (generated muons of the full simulation's pairs), weights 1, every pair (no stride);
  * the engine's random rotation in phi, reflection of eta and charge swap are switched off: g3fit3_gpu.random_inputs
    is wrapped so that only the kernel's three normals per muon are kept; every pair keeps its generated direction and
    charges (the full simulation's response belongs to them);
  * the reference point is the bare kernel (all twelve parameters zero), so the chain's "truth" is the kernel's map alone.
Seed r = 0 is the model; r = 1..NREP are the kernel's own worlds.  The map is OFF in every cache (the chain adds it as
the field O); for r = 0 a second pass with the map on gives the engine's mass m_on (known answer KB3).
A pair's validity (both muons good, kernel pT > 3.5 GeV, |kernel eta| < 2.4, 76 <= m < 106 GeV at the bare kernel) is
decided per seed.  Each cache also stores pool_idx, the index of the kept pair in the pool.

KB2 (orientation): the chunk's generated eta, phi, charge equal the pool's (eta exactly, phi to 1e-6 rad).

usage: [KF_SMOKE=1] [KF_SAMPLE=vt|all] python -B kf_extract.py -> CACHE/kf_chain<TAG>_s<r>.npz, kf_extract<TAG>.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kf_common as C  # noqa: E402

os.environ.setdefault("ZT_MODE", "smoke" if C.SMOKE else "real")
for _p in (os.path.join(C.PROBES, "2026-12-03_phi_binning"), os.path.join(C.PROBES, "2026-12-03_tables_at_solution")):
    sys.path.insert(0, _p)
import fine_engine as FE  # noqa: E402
import torch  # noqa: E402

NE, NP = 8, 12
KEYS = ("r_p", "r_n", "c_p", "c_n", "gpt_p", "gpt_n", "ptd_p", "ptd_n", "eg_p", "eg_n", "pg_p", "pg_n", "er_p", "er_n", "cdphi",
        "grp_p", "grp_n", "w", "row", "m_off", "zcell", "pool_idx")


def one_pass(GG, pool, Pd, par, seed, masks=None):
    """One kernel pass.  masks None: select and return the arrays; masks given: return the mass of the masked pairs."""
    dev, S = GG.S["dev"], GG.S
    idx_all = np.arange(int(pool["n"]), dtype=np.int64)
    m = GG.make_model("Z", Pd, idx_all, [int(seed)], n_rep=1, weights=None)
    keep, out_masks, m_on, kb2 = {k: [] for k in KEYS}, [], [], {"eta": 0.0, "phi": 0.0, "q": True}
    off = 0
    with torch.no_grad():
        for ci, ch in enumerate(m["chunks"]):
            n = int(ch["n"])
            b, mass, p1, p2 = GG.chunk_entries("Z", ch, par)
            if masks is not None:
                m_on.append(mass[masks[ci]].cpu().numpy())
                off += n
                continue
            two = np.concatenate([np.arange(off, off + n), int(pool["n"]) + np.arange(off, off + n)])
            kb2["eta"] = max(kb2["eta"], float(np.abs(ch["eta"].cpu().numpy().astype(np.float64) - pool["eta"][two].astype(np.float64)).max()))
            dphi = ch["phi"].cpu().numpy().astype(np.float64) - pool["phi"][two].astype(np.float64)
            kb2["phi"] = max(kb2["phi"], float(np.abs((dphi + np.pi) % (2.0 * np.pi) - np.pi).max()))
            kb2["q"] = kb2["q"] and bool(np.array_equal(ch["q"].cpu().numpy(), pool["q"][two]))
            pos1 = ch["pos1"]
            g = GG.group4(ch["eta"])
            ptd = ch["pt"].to(torch.float64)
            r, c = ch["r"], ch["center"]
            good = (r > -1.5) & (r > -1.0)                       # the bare kernel: rp = r
            ae = ch["eta_r"].abs()
            sel = good[:n] & good[n:] & (p1 > S["pt_min"]) & (p2 > S["pt_min"]) & (ae[:n] < S["eta_max"]) & (ae[n:] < S["eta_max"])
            sel &= (mass >= 76.0) & (mass < 106.0)
            out_masks.append(sel.clone())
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
            vals.update({"cdphi": ch["cdphi"][sel], "w": torch.ones(int(sel.sum()), dtype=torch.float64, device=dev), "row": row[sel].to(torch.float64),
                         "m_off": mass[sel], "zcell": (b >= 0)[sel].to(torch.float64),
                         "pool_idx": (torch.arange(n, device=dev) + off)[sel].to(torch.float64)})
            for k in KEYS:
                keep[k].append(vals[k].cpu().numpy())
            off += n
    GG.free(m)
    torch.cuda.empty_cache()
    if masks is not None:
        return np.concatenate(m_on)
    out = {k: np.concatenate(v) for k, v in keep.items()}
    for k in ("grp_p", "grp_n", "row"):
        out[k] = out[k].astype(np.int32)
    out["pool_idx"] = out["pool_idx"].astype(np.int64)
    out["zcell"] = out["zcell"].astype(bool)
    return out, out_masks, kb2


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import g3fit3_gpu as GG
    t0 = time.time()
    FE.layout("Z")                                               # sets the engine up once
    orig = GG.random_inputs

    def no_orientation(n, seed, charge_swap):
        rot, fe, swap, tz = orig(n, seed, charge_swap)
        return torch.zeros_like(rot), torch.ones_like(fe), None, tz

    GG.random_inputs = no_orientation
    pool = dict(np.load(os.path.join(C.CACHE, "kf_pool%s.npz" % C.TAG)))
    pool["n"] = int(pool["n"])
    tb = np.zeros(12)
    par = GG.G.par4(tb)
    kern = GG.S["kernel"]
    saved = kern.cmap.clone()
    rep = {"label": "probe; kernel passes of the full-simulation pool, orientation kept", "sample": C.SAMPLE, "smoke": C.SMOKE, "pool_pairs": pool["n"],
           "seeds": {}, "charge_symmetric_flag_of_the_engine_for_Z": bool(GG.S["f"].CHARGE_SYMMETRIC["Z"])}
    try:
        for r in range(C.NREP + 1):
            kern.cmap.zero_()
            Pd = GG.pool_to_device(pool)
            out, masks, kb2 = one_pass(GG, pool, Pd, par, C.SEED0 + r)
            if r == 0:
                kern.cmap.copy_(saved)
                out["m_on"] = one_pass(GG, pool, Pd, par, C.SEED0 + r, masks=masks)
                kern.cmap.zero_()
                rep["KB2"] = {"largest_eta_difference": kb2["eta"], "largest_phi_difference": kb2["phi"], "charges_identical": kb2["q"],
                              "pass": bool(kb2["eta"] == 0.0 and kb2["phi"] < 1e-6 and kb2["q"])}
                rep["map_mass_shift_rms_GeV"] = float(np.sqrt(np.mean((out["m_on"] - out["m_off"]) ** 2)))
                print("KB2: " + json.dumps(rep["KB2"]), flush=True)
            else:
                out["m_on"] = np.zeros(0)
            del Pd
            torch.cuda.empty_cache()
            path = os.path.join(C.CACHE, "kf_chain%s_s%d.npz" % (C.TAG, r))
            np.savez(path, stride=1, cmap=saved.cpu().numpy(), tb=tb, **{("par_" + k): np.asarray(v, dtype=np.float64) for k, v in par.items()}, **out)
            rep["seeds"][str(r)] = {"seed": C.SEED0 + r, "kept": int(out["w"].size), "file": path}
            print("seed %d: kept %d of %d pairs   (%.0f s)" % (r, out["w"].size, pool["n"], time.time() - t0), flush=True)
    finally:
        kern.cmap.copy_(saved)
        GG.random_inputs = orig
    rep["wall_s"] = time.time() - t0
    json.dump(rep, open(os.path.join(HERE, "kf_extract%s.json" % C.TAG), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
