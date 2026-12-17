# -*- coding: utf-8 -*-
"""Engine of the weighted Z table (probe level).  Same idea as ../2026-12-03_jpsi_table_cut_after_kernel/jtc_engine.py:
one kernel evaluation of a block, then the correction layer at every theta on the same smeared draws.

Spec names "<w>.<cut>.<par>[.wsq]"  with
  w   none (unit weight) | A | ATU (A x T x U evaluated on GENERATOR quantities, numpy, as zuw.py and as the tables were
      fitted) | GT (the same T and U evaluated in torch on the generator quantities: implementation check) |
      PK (T and U evaluated in torch on the POST-kernel (and post-correction) pair pT, |y| and muon pT; A on
      generator quantities): a diagnostic, not the nominal
  cut none | lo8 (the corrected softer muon pT >= 8 GeV; diagnostic)
  par all | ev | od   (parity of the pair index inside the block)
Sums as kbackend.model_cell_sums for "Z" (per = 48, lut of the Z cells, mass range 60-120, window 81-101).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PREV = os.path.join(ROOT, "probes", "2026-12-03_jpsi_step_after_kernel")
sys.path.insert(0, PREV)
import jsa_common as C  # noqa: E402  (sets sys.path)
import torch  # noqa: E402

RECIPE = os.path.join(ROOT, "probes", "2026-11-28_z_weights", "z_weight_recipe_v3.npz")
M0 = 91.1876
PRIORS = np.array([0.002, 0.15, 0.002, 0.002, 0.002, 0.003, 0.002, 0.15, 0.008, 0.008, 0.008, 0.003])
SUMS = C.SUMS
_REC = {}


def rec_t(dev, p_free=None):
    if "t" in _REC:
        return _REC["t"]
    r = np.load(RECIPE)
    f = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=dev, dtype=torch.float64)
    le, he = f(r["lo_edges"]), f(r["hi_edges"])
    _REC["t"] = {"tx": f(r["T_x"]), "tt": f(r["T"]), "ty": f(r["T_y"]), "u": f(r["U"]).reshape(le.numel() - 1, he.numel() - 1),
                 "le": le, "he": he, "p_free": float(r["p_free"])}
    return _REC["t"]


def interp(x, xp, fp):
    n = xp.numel()
    i = torch.clamp(torch.searchsorted(xp, x.contiguous(), right=True) - 1, 0, n - 2)
    x0, x1 = xp[i], xp[i + 1]
    f = torch.clamp((x - x0) / (x1 - x0), 0.0, 1.0)
    return fp[i] + f * (fp[i + 1] - fp[i])


def t_torch(R, pt, absy):
    x = torch.log1p(pt)
    ty = R["ty"]
    j0 = torch.clamp(torch.searchsorted(ty, absy.contiguous(), right=True) - 1, 0, ty.numel() - 2)
    f = torch.clamp((absy - ty[j0]) / (ty[j0 + 1] - ty[j0]), 0.0, 1.0)
    out = torch.zeros_like(x)
    for j in range(ty.numel() - 1):
        m = j0 == j
        if bool(m.any()):
            out[m] = interp(x[m], R["tx"][:, j], R["tt"][:, j]) * (1.0 - f[m]) + interp(x[m], R["tx"][:, j + 1], R["tt"][:, j + 1]) * f[m]
    return out


def u_torch(R, lo, hi):
    le, he = R["le"], R["he"]
    i = torch.clamp(torch.searchsorted(le, lo.contiguous(), right=True) - 1, 0, le.numel() - 2)
    j = torch.clamp(torch.searchsorted(he, hi.contiguous(), right=True) - 1, 0, he.numel() - 2)
    u = R["u"][i, j].clone()
    u[le[:-1][i] >= R["p_free"]] = 1.0
    return u


def parse(name):
    p = name.split(".")
    return {"w": p[0], "cut": p[1], "par": p[2], "wsq": len(p) > 3 and p[3] == "wsq"}


def run(blocks, thetas, jobs, smear=True, log=None, align_angles=False):
    """blocks: iterable of (pool, extras, seedlist, idx or None).  Returns {(tid, spec): {cell: sums}}."""
    import g3fit3_gpu as GG
    import kbackend as KB
    BL = KB.BL
    s = BL.SETUP["Z"]
    cells = BL.SETUP["Z"]["cells"]
    nc = len(cells)
    per = 48
    if "ready" not in C._GG:
        GG.setup()
        C._GG["ready"] = True
    dev = GG.S["dev"]
    R = rec_t(dev)
    win = torch.as_tensor(np.array([s["win"][0], s["win"][1]]), device=dev)
    pars = {t: GG.G.par4(v) for t, v in thetas.items()}
    acc = {}
    for t, specs in jobs.items():
        for sp in specs:
            acc[(t, sp)] = torch.zeros(nc, 7 if parse(sp)["wsq"] else 6, dtype=torch.float64, device=dev)
    for bi, (pool, extras, seedlist, idx) in enumerate(blocks):
        P = GG.pool_to_device(pool)
        n_pool = int(pool["n"])
        idx = np.arange(n_pool, dtype=np.int64) if idx is None else np.asarray(idx, dtype=np.int64)
        m = GG.make_model("Z", P, idx, [int(v) for v in seedlist], n_rep=1, weights=None)
        ext = {k: torch.as_tensor(np.ascontiguousarray(v[idx]), device=dev) for k, v in extras.items()}
        off = 0
        with torch.no_grad():
            for ch in m["chunks"]:
                n = int(ch["n"])
                if not smear:
                    ch["r"] = torch.zeros_like(ch["r"])
                    ch["center"] = torch.zeros_like(ch["center"])
                    if align_angles:
                        ch["eta_r"] = ch["eta"].to(torch.float64)
                        ph = ch["phi"].to(torch.float64)
                        ch["cdphi"] = torch.cos(ph[:n] - ph[n:])
                idxpar = (torch.arange(n, device=dev) + off) % 2
                w_gt = None
                for t, specs in jobs.items():
                    b, mass, p1, p2 = GG.chunk_entries("Z", ch, pars[t])
                    ok0 = (b >= 0) & (mass >= float(s["edges"][0])) & (mass < float(s["edges"][-1]))
                    lo_r, hi_r = torch.minimum(p1, p2), torch.maximum(p1, p2)
                    row = torch.div(b, per, rounding_mode="floor")
                    qv = torch.where(ch["pos1"], 1.0 / p1 - 1.0 / p2, 1.0 / p2 - 1.0 / p1)
                    x = mass - M0
                    pk = None
                    for sp in specs:
                        d = parse(sp)
                        ok = ok0
                        if d["cut"] == "lo8":
                            ok = ok & (lo_r >= 8.0)
                        if d["par"] == "ev":
                            ok = ok & (idxpar == 0)
                        elif d["par"] == "od":
                            ok = ok & (idxpar == 1)
                        if d["w"] == "none":
                            w = torch.ones(n, dtype=torch.float64, device=dev)
                        elif d["w"] in ext:
                            w = ext[d["w"]][off:off + n]
                        elif d["w"] == "GT":
                            if w_gt is None:
                                g1, g2 = ch["gpt"][:n], ch["gpt"][n:]
                                w_gt = ext["A"][off:off + n] * t_torch(R, ext["gpair_pt"][off:off + n], ext["gabsy"][off:off + n]) \
                                    * u_torch(R, torch.minimum(g1, g2), torch.maximum(g1, g2))
                            w = w_gt
                        elif d["w"] == "PK":
                            if pk is None:
                                e1, e2 = ch["eta_r"][:n].to(torch.float64), ch["eta_r"][n:].to(torch.float64)
                                pz, en = p1 * torch.sinh(e1) + p2 * torch.sinh(e2), p1 * torch.cosh(e1) + p2 * torch.cosh(e2)
                                qt = torch.sqrt(torch.clamp(p1 * p1 + p2 * p2 + 2.0 * p1 * p2 * ch["cdphi"], min=0.0))
                                ay = (0.5 * torch.log((en + pz) / (en - pz))).abs()
                                ay = torch.nan_to_num(ay, nan=0.0, posinf=5.0)
                                pk = ext["A"][off:off + n] * t_torch(R, qt, ay) * u_torch(R, lo_r, hi_r)
                            w = pk
                        else:
                            raise ValueError(sp)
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
                     "q2": d["sum_q2"] / d["n_win"] if d["n_win"] else float("nan"),
                     "n": d["n_win"], "n_tot": d["n_tot"]} for c, d in sums.items()}


def theta_vec(k=None, value=0.0):
    t = np.zeros(12)
    if k is not None:
        t[k] = value
    return t
