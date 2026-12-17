# -*- coding: utf-8 -*-
"""How much the layer's f_Z moves when the model weight moves (probe; numbers not to be quoted).

Written 2026-11-29 04:15 PST.  The J/psi measurement is in fcons.py; the stop clause applies to the pair of
things that eat each other's output, and today that pair is the J/psi weight and the layer.  Z is measured
here anyway, because the stop clause would apply to Z as soon as its weight uses the layer's B, and because
the Z background is only 0.6 to 6.3 per cent of its window, so the same argument is weaker there and its
strength has to be known rather than assumed.

The model sample is the layer's own Z pool (ZTG1-r, first 24 parts, no weight).  Three gross reweightings
are applied per pair: up 50 per cent where the pair's |y| proxy exceeds 0.8, and (p_soft/30)^2 and its
inverse, where p_soft is the softer muon's pT (the variable the 30 GeV charge-class boundary uses).

Known answer, written before the run: the unweighted baseline must reproduce cache.npz's f_Z to 1e-9.

usage: python -B fcons_z.py        (GPU; about three minutes)
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (os.path.join(ROOT, "task_book", "G3_payload"),
          os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"),
          os.path.join(ROOT, "probes", "2026-11-29_background_layer")):
    sys.path.insert(0, p)
import bg_layer as B  # noqa: E402

CACHE = os.path.join(ROOT, "probes", "2026-11-29_background_layer", "cache.npz")
OUT = os.path.join(HERE, "fcons_z.json")
N_PART = 24


def z_pool():
    files = sorted(glob.glob("D:/otus_program_data/ZTG1-r/part_*.bin"))[:N_PART]
    a = np.concatenate([np.fromfile(p, dtype=np.float32).reshape(-1, 22) for p in files])
    c = lambda i, j: np.concatenate([a[:, i], a[:, j]]).astype(np.float64)
    pool = {"n": int(a.shape[0]), "q": c(6, 10).astype(np.int8),
            "pt": c(3, 7).astype(np.float32), "gpt": c(3, 7).astype(np.float64),
            "eta": c(4, 8).astype(np.float32), "phi": c(5, 9).astype(np.float32)}
    return pool, a


def z_share(pool, weights):
    """The layer's model_share for Z, with an optional per-pair weight."""
    import torch
    import g3fit3_gpu as GG
    s = B.SETUP["Z"]
    all_cells = s["cells"]
    nb, per = s["edges"].size - 1, 48
    GG.setup()
    P = GG.pool_to_device(pool)
    m = GG.make_model("Z", P, np.arange(pool["n"]), [B.SEED], n_rep=1, weights=weights)
    par = GG.G.par4(None)
    h = torch.zeros(len(all_cells) * nb, dtype=torch.float64, device=GG.S["dev"])
    e = torch.as_tensor(s["edges"], device=GG.S["dev"])
    with torch.no_grad():
        for ch in m["chunks"]:
            b, mass, _, _ = GG.chunk_entries("Z", ch, par)
            ok = (b >= 0) & (mass >= float(s["edges"][0])) & (mass < float(s["edges"][-1]))
            row = torch.div(b[ok], per, rounding_mode="floor")
            ib = torch.clamp(torch.searchsorted(e, mass[ok].contiguous(), right=True) - 1, 0, nb - 1)
            w = torch.ones_like(mass[ok]) if ch["w"] is None else ch["w"][ok]
            h.index_add_(0, row * nb + ib, w)
    GG.free(m)
    h = h.reshape(len(all_cells), nb).cpu().numpy()[[all_cells.index(c) for c in s["cells"]]]
    return h / h.sum(axis=1, keepdims=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pool, a = z_pool()
    pt_soft = np.minimum(a[:, 3], a[:, 7]).astype(np.float64)
    y_proxy = 0.5 * (a[:, 4].astype(np.float64) + a[:, 8].astype(np.float64))
    variants = {"baseline (no weight)": None,
                "forward weighted up 50 per cent": 1.0 + 0.5 * (np.abs(y_proxy) > 0.8),
                "p_soft weighted up as (p/30)^2": (pt_soft / 30.0) ** 2,
                "p_soft weighted down as (p/30)^-2": (pt_soft / 30.0) ** -2}
    c, win, lo, hi, _x = B.masks("Z")
    f = {}
    for name, wv in variants.items():
        f[name] = z_share(pool, None if wv is None else wv.astype(np.float64))
        print("%-36s window %s ; control %s" % (name,
              np.round(f[name][:, win].sum(1), 6).tolist(), np.round(f[name][:, lo | hi].sum(1), 6).tolist()), flush=True)
    z = np.load(CACHE)
    base = f["baseline (no weight)"]
    out = {"baseline_against_cache_max_abs": float(np.max(np.abs(base - z["f_Z"]))),
           "window_control_baseline": {"window": base[:, win].sum(1).tolist(),
                                       "control": base[:, lo | hi].sum(1).tolist()}}
    print("baseline against cache: %.3e" % out["baseline_against_cache_max_abs"], flush=True)
    for name in variants:
        if name.startswith("baseline"):
            continue
        dw = np.abs(f[name][:, win].sum(1) - base[:, win].sum(1))
        dc = np.abs(f[name][:, lo | hi].sum(1) - base[:, lo | hi].sum(1))
        out[name] = {"max_abs_change_window_sum": float(dw.max()),
                     "max_abs_change_control_sum": float(dc.max()),
                     "rel_change_window": float((dw / base[:, win].sum(1)).max()),
                     "rel_change_control": float((dc / base[:, lo | hi].sum(1)).max())}
        print("%-36s window sum |df| %.3e (rel %.3e) ; control sum |df| %.3e (rel %.3e)"
              % (name, dw.max(), (dw / base[:, win].sum(1)).max(),
                 dc.max(), (dc / base[:, lo | hi].sum(1)).max()), flush=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
