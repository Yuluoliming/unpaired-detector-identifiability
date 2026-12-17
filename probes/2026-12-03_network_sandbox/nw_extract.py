# -*- coding: utf-8 -*-
"""Per-pair arrays of the Z model for the network sandbox (probe, sandbox seeds).

One kernel pass of the Z pool (zt_build_ref's pool, weights A x T x U, seed [20261129]) with the kernel's simulated
phi map switched OFF and theta = B (theta_ref with c = s = 0).  For every pair that lands in the six Z cells and the
window 81-101 GeV, keep what a correction that depends on each muon's own (charge, eta, phi, pT) needs:
    row      index of the pair's (eta+, phi+, eta-, phi-) bin, as map_model.py  (0 .. 9215)
    w        the pair's weight
    eta_p, phi_p, f_p      GENERATOR eta, phi (after the model's rotation and reflection) and generator pT / 45 of the
    eta_n, phi_n, f_n      positive and of the negative muon: the variables the correction layer is a function of
Only every STRIDE-th pair is kept (STRIDE = 5): the sandbox needs row averages of a smooth field, not the full pool.

Known answer KN1 (written before the run): summed over rows, the kept pairs' weights times STRIDE equal the window
weight of map_model_Z.npz's id B0 within 0.5 percent (a one-in-five sample of about ten million pairs).
usage: PHI_MODE=smoke|real python -B nw_extract.py -> D:/otus_program_data/probe_cache/phi_network_2026-12-03/z_pairs_B0.npz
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

NE, NP, STRIDE = 8, 12, 5
CACHE = "D:/otus_program_data/probe_cache/phi_network_2026-12-03"
TAG = "_smoke" if MODE == "smoke" else ""


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import zt_build_ref as ZB
    import g3fit3_gpu as GG
    import kbackend as KB
    FE.layout("Z")
    t0 = time.time()
    pool, W, nf = ZB.build_pool()
    tb = np.array(ZB.TREF, float)
    tb[[2, 3, 8, 9]] = 0.0
    s = KB.BL.SETUP["Z"]
    dev, kern = GG.S["dev"], GG.S["kernel"]
    saved = kern.cmap.clone()
    kern.cmap.zero_()
    keep = {k: [] for k in ("row", "w", "eta_p", "phi_p", "f_p", "eta_n", "phi_n", "f_n")}
    try:
        par = GG.G.par4(tb)
        Pd = GG.pool_to_device(pool)
        m = GG.make_model("Z", Pd, np.arange(int(pool["n"]), dtype=np.int64), [int(v) for v in ZB.SEED], n_rep=1, weights=None)
        wall = torch.as_tensor(np.ascontiguousarray(W["ATU"], dtype=np.float64), device=dev)
        off = 0
        with torch.no_grad():
            for ch in m["chunks"]:
                n = int(ch["n"])
                pos1 = ch["pos1"]
                ie = torch.clamp(torch.floor((ch["eta_r"] + 2.4) / 0.6).to(torch.int64), 0, NE - 1)
                ph = ch["phi"].to(torch.float64)
                jg = torch.clamp(torch.floor((ph + np.pi) / (np.pi / 6.0)).to(torch.int64), 0, NP - 1)
                iep, ien = torch.where(pos1, ie[:n], ie[n:]), torch.where(pos1, ie[n:], ie[:n])
                jp, jn = ch["j"].to(torch.int64), torch.where(pos1, jg[n:], jg[:n])
                idx = ((iep * NP + jp) * NE + ien) * NP + jn
                b, mass, p1, p2 = GG.chunk_entries("Z", ch, par)
                sel = (b >= 0) & (mass >= float(s["win"][0])) & (mass < float(s["win"][1]))
                sel &= ((torch.arange(n, device=dev) + off) % STRIDE) == 0
                et, gp = ch["eta"].to(torch.float64), ch["gpt"].to(torch.float64)
                pick = lambda a: (torch.where(pos1, a[:n], a[n:])[sel], torch.where(pos1, a[n:], a[:n])[sel])
                (ep, en), (pp, pn), (gpp, gpn) = pick(et), pick(ph), pick(gp)
                for k, v in (("row", idx[sel].to(torch.int32)), ("w", wall[off:off + n][sel].to(torch.float32)),
                             ("eta_p", ep.to(torch.float32)), ("phi_p", pp.to(torch.float32)), ("f_p", (gpp / 45.0).to(torch.float32)),
                             ("eta_n", en.to(torch.float32)), ("phi_n", pn.to(torch.float32)), ("f_n", (gpn / 45.0).to(torch.float32))):
                    keep[k].append(v.cpu().numpy())
                off += n
        GG.free(m)
    finally:
        kern.cmap.copy_(saved)
    out = {k: np.concatenate(v) for k, v in keep.items()}
    ref = np.load(os.path.join(PROBES, "2026-12-03_phi_map", "map_model_Z%s.npz" % TAG))
    w_ref = float(ref["sums"][[str(t) for t in ref["ids"]].index("B0")][..., 0].sum())
    kn1 = float(out["w"].astype(np.float64).sum() * STRIDE / w_ref - 1.0)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(os.path.join(CACHE, "z_pairs_B0%s.npz" % TAG), stride=STRIDE, **out)
    print("kept %d pairs (stride %d); KN1: kept weight x stride / window weight of B0 - 1 = %+.2e ; %.0f s" % (out["w"].size, STRIDE, kn1, time.time() - t0))
    with open(os.path.join(HERE, "nw_extract%s.json" % TAG), "w", encoding="utf-8") as f:
        json.dump({"n_kept": int(out["w"].size), "stride": STRIDE, "KN1": kn1, "KN1_pass": bool(abs(kn1) < 5e-3),
                   "file": os.path.join(CACHE, "z_pairs_B0%s.npz" % TAG)}, f, indent=1)


if __name__ == "__main__":
    main()
