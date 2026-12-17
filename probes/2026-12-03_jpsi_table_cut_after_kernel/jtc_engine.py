# -*- coding: utf-8 -*-
"""Engine of the J/psi table with the trigger steps cut after the kernel and the correction layer (probe level).

One kernel evaluation per block of pairs; the correction layer r -> r'(theta) is then applied to the SAME smeared
draws for every theta (the kernel's smear r does not depend on theta; theta enters only in g3fit3_gpu.chunk_entries),
which is what common random numbers did in the adopted table, with one kernel pass instead of 25.

Spec names  "<W1|W2>.<after|gen|none>.<all|ev|od>[.wsq]":
  weight key; cut = steps on the corrected pT p1,p2 that also form the mass (after), on the generator pT (gen), none;
  parity of the pair index inside its block (even / odd rows); .wsq = accumulate sums of w^2 times (1, x, x^2, x^3,
  x^4, qv, qv^2), x = m - 3.0969, inside the window (for the model's own sampling errors).
Sums (std): n_tot = sum w over rows that pass the mass range, the cell lookup and the cut; n_win, sum m, m^2, qv, qv^2
inside the window (kbackend.model_cell_sums, copied).  So fw = n_win / n_tot is the share of the pairs that pass the
selection AT THAT THETA.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PREV = os.path.join(ROOT, "probes", "2026-12-03_jpsi_step_after_kernel")
sys.path.insert(0, PREV)
import jsa_common as C  # noqa: E402  (sets sys.path for kbackend, kfit, g3fit3_gpu, ...)
import torch  # noqa: E402

STEP_LO, STEP_HI = 8.0, 13.0
M0 = 3.0969
PRIORS = np.array([0.002, 0.15, 0.002, 0.002, 0.002, 0.003, 0.002, 0.15, 0.008, 0.008, 0.008, 0.003])
SUMS = C.SUMS


def parse(name):
    p = name.split(".")
    return {"w": p[0].lower(), "cut": p[1], "par": p[2], "wsq": len(p) > 3 and p[3] == "wsq"}


def run(blocks, thetas, jobs, smear=True, log=None):
    """blocks: iterable of (pool, extras{w1,w2}, seedlist).  thetas: id -> 12-vector or None.  jobs: id -> [spec names].
    Returns {(tid, spec): {cell: {sums...}}}."""
    import g3fit3_gpu as GG
    import kbackend as KB
    BL = KB.BL
    s = BL.SETUP["J"]
    cells = BL.ALL_J
    nc = len(cells)
    per = 12
    if "ready" not in C._GG:
        GG.setup()
        C._GG["ready"] = True
    dev = GG.S["dev"]
    win = torch.as_tensor(np.array([s["win"][0], s["win"][1]]), device=dev)
    pars = {t: GG.G.par4(v) for t, v in thetas.items()}
    acc = {}
    for t, specs in jobs.items():
        for sp in specs:
            acc[(t, sp)] = torch.zeros(nc, 7 if parse(sp)["wsq"] else 6, dtype=torch.float64, device=dev)
    for bi, (pool, extras, seedlist) in enumerate(blocks):
        P = GG.pool_to_device(pool)
        n_pool = int(pool["n"])
        m = GG.make_model("J", P, np.arange(n_pool, dtype=np.int64), [int(v) for v in seedlist], n_rep=1, weights=None)
        ext = {k: torch.as_tensor(np.ascontiguousarray(v), device=dev) for k, v in extras.items()}
        off = 0
        with torch.no_grad():
            for ch in m["chunks"]:
                n = int(ch["n"])
                if not smear:
                    ch["r"] = torch.zeros_like(ch["r"])
                    ch["center"] = torch.zeros_like(ch["center"])
                g1, g2 = ch["gpt"][:n], ch["gpt"][n:]
                lo_g, hi_g = torch.minimum(g1, g2), torch.maximum(g1, g2)
                idxpar = (torch.arange(n, device=dev) + off) % 2
                for t, specs in jobs.items():
                    b, mass, p1, p2 = GG.chunk_entries("J", ch, pars[t])
                    ok0 = (b >= 0) & (mass >= float(s["edges"][0])) & (mass < float(s["edges"][-1]))
                    lo_r, hi_r = torch.minimum(p1, p2), torch.maximum(p1, p2)
                    cuts = {"none": ok0,
                            "after": ok0 & (lo_r >= STEP_LO) & (hi_r >= STEP_HI),
                            "gen": ok0 & (lo_g >= STEP_LO) & (hi_g >= STEP_HI)}
                    row = torch.div(b, per, rounding_mode="floor")
                    qv = torch.where(ch["pos1"], 1.0 / p1 - 1.0 / p2, 1.0 / p2 - 1.0 / p1)
                    x = mass - M0
                    for sp in specs:
                        d = parse(sp)
                        ok = cuts[d["cut"]]
                        if d["par"] == "ev":
                            ok = ok & (idxpar == 0)
                        elif d["par"] == "od":
                            ok = ok & (idxpar == 1)
                        w = ext[d["w"]][off:off + n]
                        w = torch.where(ok, w, torch.zeros_like(w))
                        inwin = ok & (mass >= win[0]) & (mass < win[1])
                        ww = torch.where(inwin, w, torch.zeros_like(w))
                        if d["wsq"]:
                            w2 = ww * ww
                            cols = torch.stack([w2, w2 * x, w2 * x * x, w2 * x ** 3, w2 * x ** 4, w2 * qv, w2 * qv * qv], dim=1)
                        else:
                            cols = torch.stack([w, ww, ww * mass, ww * mass * mass, ww * qv, ww * qv * qv], dim=1)
                        a = acc[(t, sp)]
                        for j in range(cols.shape[1]):
                            a[:, j].index_add_(0, row[ok], cols[ok, j])
                off += n
        GG.free(m)
        del P, ext
        torch.cuda.empty_cache()
        if log:
            log(bi, n_pool)
    out = {}
    for k, a in acc.items():
        a = a.cpu().numpy()
        nm = SUMS if a.shape[1] == 6 else ("w2", "w2x", "w2x2", "w2x3", "w2x4", "w2q", "w2q2")
        out[k] = {int(c): {nm[j]: float(a[i, j]) for j in range(a.shape[1])} for i, c in enumerate(cells)}
    return out


def moments_of(sums):
    return {int(c): {"fw": d["n_win"] / d["n_tot"] if d["n_tot"] else 0.0,
                     "mean": d["sum_m"] / d["n_win"] if d["n_win"] else float("nan"),
                     "var": (d["sum_m2"] / d["n_win"] - (d["sum_m"] / d["n_win"]) ** 2) if d["n_win"] else float("nan"),
                     "charge": d["sum_q"] / d["n_win"] if d["n_win"] else float("nan"),
                     "n": d["n_win"], "n_tot": d["n_tot"]} for c, d in sums.items()}


def theta_vec(k=None, value=0.0):
    t = np.zeros(12)
    if k is not None:
        t[k] = value
    return t


def blocks_from_files(paths_is_lo, rec5, cut, block_pairs, mult, seed, unique=True, adopted=False):
    """Yield blocks of about block_pairs pairs (several files concatenated) with (pool, extras, seedlist).
    unique: seed list [seed, block index] (a new set of draws per block).  Else per-file blocks with [seed]
    (the adopted per-file protocol).  adopted=True: use kpool_v5.one_file's rows (cut 7.5/12.5, w5 > 0 only)."""
    buf, bi = [], 0

    def flush():
        nonlocal buf, bi
        if not buf:
            return None
        pool = {"n": int(sum(p["n"] for p, _, _ in buf))}
        for k in ("q", "pt", "gpt", "eta", "phi"):
            pool[k] = np.concatenate([p[k][:p["n"]] for p, _, _ in buf] + [p[k][p["n"]:] for p, _, _ in buf])
        ex = {"w1": np.concatenate([a for _, a, _ in buf]), "w2": np.concatenate([b for _, _, b in buf])}
        sl = [int(seed), bi] if unique else [int(seed)]
        buf = []
        bi += 1
        return pool, ex, sl

    for path, is_lo in paths_is_lo:
        if adopted:
            r = C.KP.one_file(path, {k: rec5[k] for k in rec5})
            if r[0] is None:
                continue
            pool, _, w = r
            w1 = w2 = w
        else:
            r = C.load_loose(path, rec5, cut)
            if r is None:
                continue
            pool, w1, w2, pto = r
            if is_lo:
                m = pto < 20.0
                w1 = np.where(m, w1 * mult, w1)
                w2 = np.where(m, w2 * mult, w2)
        buf.append((pool, w1, w2))
        if (not unique) or sum(p["n"] for p, _, _ in buf) >= block_pairs:
            yield flush()
    b = flush()
    if b is not None:
        yield b
