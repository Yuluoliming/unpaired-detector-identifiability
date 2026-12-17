# -*- coding: utf-8 -*-
"""g3fit3_gpu -- the hot path of g3fit3.py on a GPU (2026-11-26).  Sandbox code; nothing here is a result.

What moves to the GPU: the kernel draw, the kernel centre, the correction layer, the bin of every pair, the
mass, and the ten sums per bin.  What stays as it is in g3fit3.py: the random numbers (numpy generators with
the same seeds, so a GPU model is the same model as the CPU one), the draw of the pairs from the pool, the
statistics from the sums, the fit, and all the algebra.

The functions mirror g3fit3's line by line: make_chunk, make_model, chunk_entries, chunk_sums, model_sums,
stat_vec, pseudo_data, model_for_pe, one_pe, plus_minus, reference_model, reference_arrays, make_form.  The
frozen kernel module is not changed: a copy of the kernel object is moved to the device.

Not bit-identical to the CPU: erf, log, cos, sin, cosh, sinh differ in the last bit between the two, and the
sums are added in another order.  check_gpu.py measures the difference.

Chunks.  The CPU keeps chunks of 60,000 pair-draws (cache); here a chunk is PIECE pair-draws (default two
million).  The seed of a chunk depends on its position, so a GPU model equals the CPU model built with the
same chunk size (set g3fit3.PIECE to the same number), not the CPU model with 60,000.
"""
import copy
import os
import time

import numpy as np
import torch

import g3fit as G
import g3fit2 as G2
import g3fit3 as G3

PIECE = int(os.environ.get("G3FIT3_GPU_PIECE", "2000000"))
RNG = os.environ.get("G3FIT3_GPU_RNG", "numpy")          # "numpy" (as g3fit3) or "torch" (made on the device)
S = {}                                      # device, kernel copy, constants


def setup(device="cuda", threads=None):
    """Load everything g3fit3.setup loads and put a copy of the kernel on the device."""
    f = G3.setup(threads)
    st = f.stack()
    dev = torch.device(device)
    grid = st["grid"]
    f64 = torch.float64
    S.clear()
    S.update({"dev": dev, "kernel": copy.deepcopy(st["kernel"]).to(dev).eval(), "f": f,
              "edges4": torch.as_tensor(np.asarray(f.EDGES4[1:], dtype=np.float64), device=dev),
              "eta_edges": torch.as_tensor(np.asarray(grid.ETA_EDGES, dtype=np.float64), device=dev),
              "pt_edges": torch.as_tensor(np.asarray(grid.PT_EDGES, dtype=np.float64), device=dev),
              "pt_min": float(grid.MUON_PT_MIN), "eta_max": float(grid.MUON_ABS_ETA_MAX), "n_pt": int(grid.N_PT_BINS),
              "lut": {}, "f64": f64})
    for res in ("Z", "J"):
        lut = np.full(64, -1, dtype=np.int64)
        lut[np.asarray(f.RES[res]["cells"]) + 1] = np.arange(len(f.RES[res]["cells"]))
        S["lut"][res] = torch.as_tensor(lut, device=dev)
    return f


def dev():
    return S["dev"]


def t(a, dtype=None):
    """A numpy array as a tensor on the device (dtype kept unless given)."""
    return torch.as_tensor(np.ascontiguousarray(a), device=S["dev"]) if dtype is None else \
        torch.as_tensor(np.ascontiguousarray(a), device=S["dev"]).to(dtype)


def pool_to_device(pool):
    """The arrays of a pool the chunks need, on the device.  The numpy pool is kept beside them."""
    out = {"n": int(pool["n"]), "np": pool}
    for k in ("q", "pt", "gpt", "eta", "phi", "rpt", "reta", "rphi"):
        if k in pool:
            out[k] = t(pool[k])
    return out


def group4(eta):
    """fsh2.group4 on a tensor: 0..3, 4 beyond the last edge."""
    return torch.searchsorted(S["edges4"], eta.to(torch.float64).abs().contiguous(), right=True)


# ----------------------------------------------------------------------------- chunks and models
def random_inputs(n, seed, charge_swap):
    """The random numbers of one chunk of n pairs: rotation in phi and reflection of eta (one per pair, the same
    for its two muons), the swap of the charges (one per pair, or None), and three standard normals per muon.
    RNG = "numpy": numpy generators with g3fit3's seeds, made on the CPU (the same numbers as g3fit3.make_chunk).
    RNG = "torch": a generator of the device seeded from the same list of integers (other numbers, same laws)."""
    if RNG == "numpy":
        rng = np.random.default_rng(seed + [0])
        rot = t(np.tile(rng.uniform(0.0, 2.0 * np.pi, n), 2))
        fe = t(np.tile(rng.integers(0, 2, n) * 2 - 1, 2))
        swap = t(np.tile(rng.integers(0, 2, n) * 2 - 1, 2)) if charge_swap else None
        tz = t(np.random.default_rng(seed + [1]).standard_normal((2 * n, 3)).astype(np.float32))
        return rot, fe, swap, tz
    d = S["dev"]
    gen = torch.Generator(device=d)
    gen.manual_seed(int(np.random.SeedSequence(seed + [0]).generate_state(1, dtype=np.uint64)[0] >> np.uint64(1)))
    rot = (torch.rand(n, generator=gen, device=d, dtype=torch.float64) * (2.0 * np.pi)).repeat(2)
    fe = (torch.randint(0, 2, (n,), generator=gen, device=d) * 2 - 1).repeat(2)
    swap = (torch.randint(0, 2, (n,), generator=gen, device=d) * 2 - 1).repeat(2) if charge_swap else None
    tz = torch.randn((2 * n, 3), generator=gen, device=d, dtype=torch.float32)
    return rot, fe, swap, tz


def make_chunk(res, P, idx, seed, fullsim=False):
    """g3fit3.make_chunk on the device.  P: pool_to_device(pool); idx: numpy pair indices."""
    f, k, n0, n = S["f"], S["kernel"], P["n"], int(idx.size)
    seed = [int(v) for v in seed]
    ti = t(np.asarray(idx, dtype=np.int64))
    two = torch.cat([ti, n0 + ti])
    q, pt, gpt, eta, phi = (P[key][two] for key in ("q", "pt", "gpt", "eta", "phi"))
    if fullsim:
        rpt = P["rpt"][two]
        ok = rpt > 0.0
        r = torch.where(ok, gpt / torch.where(ok, rpt, torch.ones_like(rpt)) - 1.0, torch.full_like(gpt, -2.0))
        eta_r, phi_r = P["reta"][two].to(torch.float64), P["rphi"][two].to(torch.float64)
    else:
        rot, fe, swap, tz = random_inputs(n, seed, f.CHARGE_SYMMETRIC[res])
        eta = (eta.to(torch.float64) * fe).to(torch.float32)
        phi = (torch.remainder(phi.to(torch.float64) + rot + np.pi, 2.0 * np.pi) - np.pi).to(torch.float32)
        if swap is not None:
            q = (q.to(torch.int64) * swap).to(torch.int8)
        with torch.no_grad():
            out = k(q, pt, eta, phi, tz)
        ptk = out["pt_reco"].to(torch.float64)
        vk = ptk > 0.0
        r = torch.where(vk, gpt / torch.where(vk, ptk, torch.ones_like(ptk)) - 1.0, torch.full_like(gpt, -2.0))
        eta_r, phi_r = out["eta_reco"].to(torch.float64), out["phi_reco"].to(torch.float64)
        del tz, out, ptk, vk
    with torch.no_grad():
        center = k.rk_from_u(q, pt, eta, phi, torch.full((2 * n,), 0.5, dtype=torch.float32, device=S["dev"])).to(torch.float64)
    pos1 = q[:n] > 0
    n_phi = f.N_PHI
    j = torch.clamp(torch.floor((torch.where(pos1, phi_r[:n], phi_r[n:]) + np.pi) / (2.0 * np.pi / n_phi)).to(torch.int64), 0, n_phi - 1)
    if f.N_CLS[res] == 1:
        cls = torch.zeros(n, dtype=torch.int64, device=S["dev"])
    else:
        g2 = torch.clamp(group4(eta_r) // 2, max=1)
        cls = 2 * torch.where(pos1, g2[:n], g2[n:]) + torch.where(pos1, g2[n:], g2[:n])
    return {"n": n, "q": q, "pt": pt, "gpt": gpt, "eta": eta, "phi": phi, "r": r, "center": center, "eta_r": eta_r,
            "cdphi": torch.cos(phi_r[:n] - phi_r[n:]), "pos1": pos1, "j": j.to(torch.int8), "cls": cls.to(torch.int8),
            "w": None, "sub": None, "seed": seed}


def make_model(res, P, idx, seed, n_rep=None, groups=False, weights=None, fullsim=False, piece=None):
    """g3fit3.make_model on the device, in chunks of `piece` pair-draws (default PIECE)."""
    piece = int(PIECE if piece is None else piece)
    n_rep = int(G3.N_REP[res] if n_rep is None else n_rep)
    cp = min(G3.COPIES[res], n_rep)
    seed = [int(v) for v in seed]
    sub = np.random.default_rng(seed + [9]).integers(0, S["f"].N_JK, idx.size) if groups else None
    wts = None if weights is None else np.asarray(weights, dtype=np.float64)
    chunks, pid = [], np.tile(np.arange(idx.size), cp)
    for k in range(n_rep // cp):
        for p, lo in enumerate(range(0, pid.size, piece)):
            sl = pid[lo:lo + piece]
            ch = make_chunk(res, P, idx[sl], seed + [k, p], fullsim)
            ch.update({"w": None if wts is None else t(wts[sl]), "sub": None if sub is None else t(sub[sl].astype(np.int64)),
                       "block": k})
            chunks.append(ch)
    return {"res": res, "chunks": chunks, "n_rep": (n_rep // cp) * cp, "n_blocks": n_rep // cp, "n_pairs": int(idx.size),
            "w_total": float(idx.size if weights is None else np.sum(weights)), "gpu": True}


def chunk_entries(res, ch, par, form=None):
    """g3fit3.chunk_entries on the device: bin of every pair (-1: not used), mass, the two corrected pT."""
    f, n = S["f"], ch["n"]
    r = ch["r"] if form is None else form(ch)
    g = group4(ch["eta"])

    def pick(name):
        return t(np.concatenate([np.asarray(par[name], dtype=np.float64), [0.0]]))[g]

    ptd, ph = ch["pt"].to(torch.float64), ch["phi"].to(torch.float64)
    x = ch["q"].to(torch.float64) * ptd / f.PT_REF
    shift = x * (pick("c") * torch.cos(ph) + pick("s") * torch.sin(ph) + pick("d")) + pick("a") - pick("eps") / ptd
    rp = torch.where(g < 4, ch["center"] + (1.0 + pick("kappa")) * (r - ch["center"]) + shift, r)
    good = (r > -1.5) & (rp > -1.0)
    pt = ch["gpt"] / (1.0 + torch.where(good, rp, torch.zeros_like(rp)))
    del shift, x, ph, ptd, rp
    p1, p2 = pt[:n], pt[n:]
    ae = ch["eta_r"].abs()
    a1, a2 = ae[:n], ae[n:]
    pbar, abar = 0.5 * (p1 + p2), 0.5 * (a1 + a2)
    ee, pe = S["eta_edges"], S["pt_edges"]
    ieta = torch.searchsorted(ee, abar.contiguous(), right=True) - 1
    ipt = torch.searchsorted(pe, pbar.contiguous(), right=True) - 1
    valid = ((p1 > S["pt_min"]) & (p2 > S["pt_min"]) & (a1 < S["eta_max"]) & (a2 < S["eta_max"])
             & (abar >= ee[0]) & (abar < ee[-1]) & (pbar >= pe[0]) & (pbar < pe[-1]))
    cell = torch.where(valid, ieta * S["n_pt"] + ipt, torch.full_like(ieta, -1))
    row = S["lut"][res][cell + 1]
    ok = good[:n] & good[n:] & (row >= 0)
    b = torch.where(ok, (row * f.N_PHI + ch["j"].to(torch.int64)) * f.N_CLS[res] + ch["cls"].to(torch.int64),
                    torch.full_like(row, -1))
    ch1, sh = torch.cosh(ch["eta_r"]), torch.sinh(ch["eta_r"])
    mm = f.M_MU * f.M_MU
    e1 = torch.sqrt(p1 * p1 * ch1[:n] ** 2 + mm)
    e2 = torch.sqrt(p2 * p2 * ch1[n:] ** 2 + mm)
    m = torch.sqrt(torch.clamp(2.0 * mm + 2.0 * (e1 * e2 - p1 * p2 * (ch["cdphi"] + sh[:n] * sh[n:])), min=0.0))
    return b, m, p1, p2


def chunk_sums(res, ch, par, form=None, groups=1):
    """g3fit3.chunk_sums on the device: a tensor (groups, bins, N_S)."""
    f = S["f"]
    cfg, nb = f.RES[res], f.n_bins(res, "split")
    b, m, p1, p2 = chunk_entries(res, ch, par, form)
    sel = (b >= 0) & (m >= cfg["win"][0]) & (m < cfg["win"][1])
    ix = torch.where(sel, b, torch.zeros_like(b))
    if groups > 1:
        ix = ix + ch["sub"] * nb
    x = m - cfg["m"]
    i1, i2 = 1.0 / p1, 1.0 / p2
    qv = torch.where(ch["pos1"], i1 - i2, i2 - i1)
    one = sel.to(torch.float64)
    ww = one if ch["w"] is None else one * ch["w"]
    zero = torch.zeros_like(x)
    x, qv = torch.where(sel, x, zero), torch.where(sel, qv, zero)      # entries outside carry weight zero; keep them finite
    cols = torch.stack([ww, ww * x, ww * x * x, ww * x ** 3, ww * x ** 4, ww * qv, ww * qv * qv, ww * x * qv, ww * x * x * qv, one], dim=1)
    out = torch.zeros((groups * nb, G3.N_S), dtype=torch.float64, device=S["dev"])
    out.index_add_(0, ix, cols)
    return out.reshape(groups, nb, G3.N_S)


def model_sums(model, theta, form=None, split=False):
    """g3fit3.model_sums for a GPU model; returns numpy arrays of the same shapes."""
    par, res = G.par4(theta), model["res"]
    with torch.no_grad():
        if split:
            n_jk = S["f"].N_JK
            out = torch.zeros((model["n_blocks"], n_jk, S["f"].n_bins(res, "split"), G3.N_S), dtype=torch.float64, device=S["dev"])
            for ch in model["chunks"]:
                out[ch["block"]] += chunk_sums(res, ch, par, form, n_jk)
            return out.cpu().numpy()
        tot = None
        for ch in model["chunks"]:
            s = chunk_sums(res, ch, par, form)[0]
            tot = s if tot is None else tot + s
        return tot.cpu().numpy()


def stat_vec(models, theta, used, form=None):
    return G.flat({res: G3.stats3(res, model_sums(models[res], theta, form))[0] for res in used}, used)


def plus_minus(model, theta0=None, split=False):
    t0, out = G.theta_array(theta0), []
    for p in range(12):
        side = []
        for sign in (1.0, -1.0):
            th = t0.copy()
            th[p] += sign * G3.step_of(model["res"], p)
            side.append(model_sums(model, th, split=split))
        out.append(side)
    return np.array(out)


def reference_model(res, P, seed, mask=None, piece=None):
    pool = P["np"]
    idx = np.arange(pool["n"]) if mask is None else np.flatnonzero(mask)
    wts = pool["w"][idx] if "w" in pool and not np.all(pool["w"] == 1.0) else None
    return make_model(res, P, idx, seed, groups=True, weights=wts, piece=piece)


def reference_arrays(model):
    return {"sums0": model_sums(model, None, split=True), "sums_pm": plus_minus(model, None, split=True),
            "n_rep": model["n_rep"], "w_total": model["w_total"], "n_pairs": model["n_pairs"]}


def free(*models):
    """Drop the tensors of models and give the memory back to the device."""
    for m in models:
        if m is not None:
            m["chunks"].clear()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- pseudo-experiments
def pseudo_data(res, P, n_d, theta_star, seed, form=None, fullsim_idx=None, piece=None):
    seed = [int(v) for v in seed]
    if fullsim_idx is None:
        sample = make_model(res, P, G3.draw_pairs(P["np"], n_d, np.random.default_rng(seed + [5])), seed, n_rep=1, piece=piece)
    else:
        sample = make_model(res, P, fullsim_idx, seed, n_rep=1, fullsim=True, piece=piece)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = G3.stats3(res, model_sums(sample, theta_star, form))[0]
    free(sample)
    return out


def model_for_pe(res, P, seed, piece=None):
    seed = [int(v) for v in seed]
    return make_model(res, P, G3.draw_pairs(P["np"], P["n"], np.random.default_rng(seed + [5])), seed, piece=piece)


def one_pe(cfg, pools, theta_star, seed, form=None, recompute=None, exact_chi2=False, timer=None, piece=None):
    """g3fit3.one_pe with the data, the model and every evaluation of S on the device.  pools: {res: pool_to_device}."""
    t0 = time.time()
    used = cfg["used"]
    obs = {res: pseudo_data(res, pools[res], cfg["n_d"][res], theta_star, list(seed) + [1, i], form, piece=piece)
           for i, res in enumerate(used)}
    torch.cuda.synchronize()
    t1 = time.time()
    models = {res: model_for_pe(res, pools[res], list(seed) + [2, i], piece=piece) for i, res in enumerate(used)}
    torch.cuda.synchronize()
    t2 = time.time()
    with np.errstate(divide="ignore", invalid="ignore"):
        out = G3.fit3(G.flat(obs, used), lambda th: stat_vec(models, th, used), cfg["J"], cfg["C"], cfg["prior"], cfg["err"],
                      recompute=recompute, exact_chi2=exact_chi2)
    if timer is not None:
        timer.append({"data_s": t1 - t0, "model_s": t2 - t1, "fit_s": time.time() - t2, "evals": out["evals"]})
    free(*models.values())
    return out


# ----------------------------------------------------------------------------- out-of-family forms (6.7)
def make_form(kind, amp, hw=None):
    """g3fit3.make_form for GPU chunks; amp for "c" and "d" may be one number or one per |eta| group."""
    def form(ch):
        f = S["f"]
        r, c = ch["r"], ch["center"]
        g = group4(ch["eta"])
        act, g2 = (r > -1.5) & (g < 4), torch.clamp(g // 2, max=1)
        ptd = ch["pt"].to(torch.float64)
        if kind == "a":
            new = c + (1.0 + amp * (ptd / f.PT_REF - 1.0)) * (r - c)
        elif kind == "b":
            ph = ch["phi"].to(torch.float64)
            new = r + ch["q"].to(torch.float64) * ptd / f.PT_REF * amp * (torch.cos(2.0 * ph) + torch.sin(2.0 * ph))
        elif kind == "c":
            d, lim = r - c, 3.0 * t(np.asarray(hw, dtype=np.float64))[g2]
            ex = d.abs() - lim
            tt = t(np.broadcast_to(np.asarray(amp, dtype=np.float64), (2,)).copy())[g2]
            new = torch.where(ex > 0.0, c + torch.sign(d) * (lim + (1.0 + tt) * ex), r)
        elif kind == "d":
            lim = 3.0 * t(np.asarray(hw, dtype=np.float64))[g2]
            p_rej = 1.0 - t(np.asarray(amp, dtype=np.float64))[g2]
            rng, new = np.random.default_rng(ch["seed"] + [7]), r.clone()
            todo = torch.nonzero(act & ((r - c).abs() > lim) & (t(rng.random(int(r.numel()))) < p_rej)).flatten()
            for it in range(8):
                if todo.numel() == 0:
                    break
                tz = t(np.random.default_rng(ch["seed"] + [8, it]).standard_normal((int(todo.numel()), 3)).astype(np.float32))
                with torch.no_grad():
                    out = S["kernel"](ch["q"][todo], ch["pt"][todo], ch["eta"][todo], ch["phi"][todo], tz)
                ptk = out["pt_reco"].to(torch.float64)
                vk = ptk > 0.0
                rn = torch.where(vk, ch["gpt"][todo] / torch.where(vk, ptk, torch.ones_like(ptk)) - 1.0, torch.full_like(ptk, -2.0))
                new[todo] = rn
                keep = (rn > -1.5) & ((rn - c[todo]).abs() > lim[todo]) & (t(rng.random(int(todo.numel()))) < p_rej[todo])
                todo = todo[keep]
        else:
            raise ValueError(kind)
        return torch.where(act, new, r)
    return form
