# -*- coding: utf-8 -*-
"""The stretch function: the engine (probe; GPU).

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.

What it is.  The twelve-parameter family stretches the kernel's random part by one number per |eta| group:
    r' = center + (1 + kappa_g) (r - center) + shift,          r = pT_gen / pT_reco - 1.
Here the one number becomes a function of where the muon sits in the kernel's own residual distribution and of its pT:
    d  = r - center                      the kernel's random part (center = the kernel's median at that muon)
    hw = (r(u = 0.8413) - r(u = 0.1587)) / 2     the kernel's local 68.27 % half-width at that muon (its quantile
                                         function k.rk_from_u at the muon's q, pT, eta, phi; the simulated map cancels)
    z  = |d| / hw                        distance from the core in units of the local half-width
    d' = sign(d) hw  sum_j S_j len_j(z)  len_j(z) = length of [0, z] inside the j-th z interval
    S_j = slope of the j-th interval at this muon: linear interpolation in ln pT_gen between the pT nodes (clamped
          outside), one table per |eta| group (below / above 1.2) and, for the intervals beyond z = 2, per side
          (side 0: d < 0, reconstructed pT above the median, mass moves up; side 1: d > 0, mass moves down)
    r' = center + d' + shift             shift = the family's a - eps / pT (+ d term), c = s = 0
The map d -> d' is monotone as long as every slope is positive (the slopes are exp of the parameters), so it never
folds the residual distribution.  All slopes equal to 1 + kappa_g is the family's stretch exactly.
The direction term of 2026-12-04 (the stored direction turns with the momentum error) is driven by d'.

Parameters: lam[g, n, k] = ln slope; g: 2 |eta| groups; n: the pT nodes; k: 0 core (z in [KNOTS[0], KNOTS[1]), both
sides), 1 shoulder (second interval, both sides), then for every further interval two entries: side 0, side 1.

The passes copy the loops of probes/2026-12-04_remaining_nonclosure/rn_z_shape.py (model_pass) and rn_j_shape.py
(my_pass): the same pools, seeds, kernel draws, weights (Z: A x T x U; J/psi: W1 x opening-angle table x pass
probability, trigger step on the reconstructed pT); only the entries of a chunk are computed with the map above.
Every variant (a slope table and a parameter vector) is evaluated on the same draws in one streaming pass.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
TP = os.path.join(PROBES, "2026-12-04_twelve_parameters_under_the_rule")
RN = os.path.join(PROBES, "2026-12-04_remaining_nonclosure")
sys.path.insert(0, TP)
sys.path.insert(0, HERE)
os.environ.setdefault("TP_MODE", "real")
import tp_build as B  # noqa: E402  (sets the paths of the engines)
import torch  # noqa: E402

F64 = torch.float64
from sf_par import (CELLS_J, CELLS_Z, KNOTS, M0_J, MRES_Z, NG, NK, NLAM, NODES, NPT, NZ, lam_uniform, table_from,  # noqa: E402,F401
                    theta_fixed)

U_LO, U_HI = 0.15865525393145707, 0.8413447460685429     # the central 68.27 %
PER_Z, PER_J, NB_Z = 48, 12, 60
ZCOUNT = (0.0, 1.0, 2.0, 3.5, 6.0, 10.0)                 # for the population report only
J = lambda p: json.load(open(p, encoding="utf-8"))
tl = lambda m: print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)
E = {}


# ----------------------------------------------------------------------------- the engine
def init():
    if E:
        return E
    import zt_build_ref as ZB
    import jtc_build_ref as JB
    import tp_engine as TE
    import g3fit3_gpu as GG
    import kbackend as KB
    TT = TE.TT
    if "ready" not in TE.C._GG:
        GG.setup()
        TE.C._GG["ready"] = True
    TT.install(GG)
    TT.STATE["on"] = True
    dev = GG.S["dev"]
    kn = torch.tensor(KNOTS, dtype=F64, device=dev)
    wd = torch.cat([kn[1:] - kn[:-1], torch.full((1,), float("inf"), dtype=F64, device=dev)])
    E.update(ZB=ZB, JB=JB, TE=TE, GG=GG, KB=KB, TT=TT, dev=dev, kernel=GG.S["kernel"], knots=kn, width=wd,
             lnodes=torch.log(torch.tensor(NODES, dtype=F64, device=dev)),
             zcount=torch.tensor(ZCOUNT[1:], dtype=F64, device=dev))
    return E


def slim(ch):
    """Everything of a chunk the map needs that does not depend on the variant."""
    GG, TT, k, dev = E["GG"], E["TT"], E["kernel"], E["dev"]
    n = int(ch["n"])
    pre = TT.get_pre(ch)
    r, c = ch["r"], ch["center"]
    d = r - c
    u = torch.full((2 * n,), U_HI, dtype=torch.float32, device=dev)
    hi = k.rk_from_u(ch["q"], ch["pt"], ch["eta"], ch["phi"], u).to(F64)
    u.fill_(U_LO)
    lo = k.rk_from_u(ch["q"], ch["pt"], ch["eta"], ch["phi"], u).to(F64)
    hw = (0.5 * (hi - lo)).clamp(min=1e-9)
    z = d.abs() / hw
    side = (d > 0).to(torch.int64)
    g4 = GG.group4(ch["eta"])
    corr = g4 < 4
    g2 = torch.clamp(torch.div(g4, 2, rounding_mode="floor"), max=NG - 1)
    x = torch.log(ch["gpt"].to(F64))
    ln = E["lnodes"]
    i0 = torch.clamp(torch.searchsorted(ln, x.contiguous(), right=True) - 1, 0, NPT - 2)
    frac = torch.clamp((x - ln[i0]) / (ln[i0 + 1] - ln[i0]), 0.0, 1.0)
    length = torch.minimum(torch.clamp(z[:, None] - E["knots"][None, :], min=0.0), E["width"][None, :])
    return {"n": n, "pre": pre, "d": d, "shw": torch.where(d >= 0, hw, -hw), "z": z, "side": side, "corr": corr, "g2": g2, "bad": r <= -1.5,
            "row0": (g2 * NPT + i0) * 2 + side, "frac": frac, "len": length, "hw": hw}


def entries(res, ch, sl, T, par, term=True, with_cd=False):
    """g3fit3_gpu.chunk_entries with the stretch function T (tensor [g, n, side, j]) in place of 1 + kappa.
    term: the direction term (driven by d'); off: the kernel's own opening angle.  with_cd: also cos(delta phi)."""
    TT, n, pre = E["TT"], sl["n"], sl["pre"]
    Tt = T.reshape(-1, NZ)
    S = Tt[sl["row0"]] * (1.0 - sl["frac"])[:, None] + Tt[sl["row0"] + 2] * sl["frac"][:, None]
    dp = sl["shw"] * (S * sl["len"]).sum(dim=1)
    del S
    ch2 = dict(ch)
    if term:
        drive = torch.where(sl["corr"], dp, sl["d"])
        pos1 = ch["pos1"]
        dr_p, dr_n = torch.where(pos1, drive[:n], drive[n:]), torch.where(pos1, drive[n:], drive[:n])
        dl = -pre["lev_n"] * dr_n - pre["lev_p"] * dr_p                   # as tp_term.cos_dphi, driven by d'
        ch2["cdphi"] = pre["cos_split"] * torch.cos(dl) - pre["sin_split"] * torch.sin(dl)
    rnew = torch.where(sl["corr"] & ~sl["bad"], ch["center"] + dp, ch["r"])
    out = TT.STATE["orig"](res, ch2, par, form=lambda _c: rnew)
    return out + (ch2["cdphi"],) if with_cd else out


def _tensors(variants):
    """variants: {name: (lam or table, theta12)} -> {name: (table tensor, par4)}."""
    GG, dev = E["GG"], E["dev"]
    out = {}
    for name, (lam, th) in variants.items():
        T = np.asarray(lam, dtype=np.float64)
        T = table_from(T) if T.size == NLAM and T.ndim == 1 else T
        out[name] = (torch.as_tensor(np.ascontiguousarray(T), dtype=F64, device=dev), GG.G.par4(theta_fixed(th)))
    return out


def _count(pop, sl, ok, w, n):
    """Weighted muon populations per z interval of ZCOUNT and side, pairs that enter the histogram."""
    for half in (slice(0, n), slice(n, 2 * n)):
        zz, sd, cr = sl["z"][half][ok], sl["side"][half][ok], sl["corr"][half][ok]
        iz = torch.searchsorted(E["zcount"], zz.contiguous(), right=True)
        pop.index_add_(0, (sd * len(ZCOUNT) + iz)[cr], w[ok][cr])


def z_pass(variants, w2_for=None, count=False):
    """Sums of (w, w x, w x^2), x = m - 91.1876, per cell (the engine's six) and 1 GeV bin from 60 to 120, per variant.
    Returns {name: array (6, 60, 3)}, the sum of w^2 per cell and bin of the variant w2_for, the populations."""
    init()
    GG, ZB, KB, dev = E["GG"], E["ZB"], E["KB"], E["dev"]
    V = _tensors(variants)
    pool, W, nf = ZB.build_pool()
    cells = list(KB.BL.SETUP["Z"]["cells"])
    nc = len(cells)
    acc = {t: torch.zeros(nc * NB_Z, 3, dtype=F64, device=dev) for t in V}
    acc2 = torch.zeros(nc * NB_Z, dtype=F64, device=dev)
    pop = torch.zeros(2 * len(ZCOUNT), dtype=F64, device=dev)
    P = GG.pool_to_device(pool)
    m = GG.make_model("Z", P, np.arange(int(pool["n"]), dtype=np.int64), [int(v) for v in ZB.SEED], n_rep=1, weights=None)
    wt = torch.as_tensor(np.ascontiguousarray(W["ATU"]), device=dev)
    off = 0
    with torch.no_grad():
        for ch in m["chunks"]:
            n = int(ch["n"])
            w = wt[off:off + n]
            sl = slim(ch)
            for t, (T, par) in V.items():
                b, mass, p1, p2 = entries("Z", ch, sl, T, par)
                ok = (b >= 0) & (mass >= 60.0) & (mass < 120.0)
                row = torch.div(b, PER_Z, rounding_mode="floor")
                ib = torch.clamp(torch.floor(mass - 60.0).long(), 0, NB_Z - 1)
                flat = (row * NB_Z + ib)[ok]
                x, ww = (mass - MRES_Z)[ok], w[ok]
                a = acc[t]
                a[:, 0].index_add_(0, flat, ww)
                a[:, 1].index_add_(0, flat, ww * x)
                a[:, 2].index_add_(0, flat, ww * x * x)
                if t == w2_for:
                    acc2.index_add_(0, flat, ww * ww)
                    if count:
                        _count(pop, sl, ok, w, n)
            off += n
            del sl
    GG.free(m)
    E["TT"].STATE["last"] = None
    del P, wt
    torch.cuda.empty_cache()
    return ({t: a.view(nc, NB_Z, 3).cpu().numpy() for t, a in acc.items()}, acc2.view(nc, NB_Z).cpu().numpy(),
            pop.view(2, len(ZCOUNT)).cpu().numpy(), cells)


def j_setup():
    if "jblocks" in E:
        return
    init()
    JB, TE = E["JB"], E["TE"]
    table = J(os.path.join(TP, "tables_J_mix_cs0", "tp_build.json"))["table"]
    B.j_options(TE, "mix", table)
    rec5 = np.load(JB.C.REC5)
    rec5 = {k: rec5[k] for k in rec5.files}
    files, hi, lo = JB.file_list(200, 50)
    mult = JB.mult_for(hi, lo)
    E["jblocks"] = lambda: TE.blocks_from_files(files, rec5, (7.0, 12.0), 5_000_000, mult, 20261204)
    E["jtable"] = table


def j_pass(variants, w2_for=None, count=False, nblocks=None, log=True):
    """Sums of (w, w x, w x^2), x = m - 3.0969, per cell (the eight) and bin of the layer's 95 bins of 2.60-3.55 GeV."""
    j_setup()
    GG, TE, KB, TT, dev = E["GG"], E["TE"], E["KB"], E["TT"], E["dev"]
    V = _tensors(variants)
    s = KB.BL.SETUP["J"]
    cells = list(KB.BL.ALL_J)
    nc = len(cells)
    edges = torch.as_tensor(np.asarray(s["edges"], dtype=np.float64), device=dev)
    nb = edges.numel() - 1
    lo_m, hi_m = float(s["edges"][0]), float(s["edges"][-1])
    ded = torch.as_tensor(np.asarray(TE.OPT["dtable"]["edges"], dtype=np.float64), device=dev)
    dtab = torch.ones(nc, ded.numel() - 1, dtype=F64, device=dev)
    for c_, v_ in TE.OPT["dtable"]["T"].items():
        dtab[cells.index(int(c_))] = torch.as_tensor(np.asarray(v_, dtype=np.float64), device=dev)
    acc = {t: torch.zeros(nc * nb, 3, dtype=F64, device=dev) for t in V}
    acc2 = torch.zeros(nc * nb, dtype=F64, device=dev)
    pop = torch.zeros(2 * len(ZCOUNT), dtype=F64, device=dev)
    t0 = time.time()
    for bi, (pool, extras, seedlist) in enumerate(E["jblocks"]()):
        if nblocks is not None and bi >= nblocks:
            break
        P = GG.pool_to_device(pool)
        n_pool = int(pool["n"])
        m = GG.make_model("J", P, np.arange(n_pool, dtype=np.int64), [int(v) for v in seedlist], n_rep=1, weights=None)
        w1 = torch.as_tensor(np.ascontiguousarray(extras["w1"]), device=dev)
        off = 0
        with torch.no_grad():
            for ch in m["chunks"]:
                n = int(ch["n"])
                eps = TT.pass_weight(ch)
                sl = slim(ch)
                dgen = torch.as_tensor(sl["pre"]["d_gen"], device=dev)
                tbin = torch.bucketize(dgen, ded[1:-1].contiguous(), right=True)
                for t, (T, par) in V.items():
                    b, mass, p1, p2 = entries("J", ch, sl, T, par)
                    lo_r, hi_r = torch.minimum(p1, p2), torch.maximum(p1, p2)
                    ok = (b >= 0) & (mass >= lo_m) & (mass < hi_m) & (lo_r >= TE.STEP_LO) & (hi_r >= TE.STEP_HI)
                    row0 = torch.div(b, PER_J, rounding_mode="floor")
                    w = w1[off:off + n] * dtab[row0.clamp(min=0), tbin] * eps
                    ib = torch.clamp(torch.searchsorted(edges, mass[ok].contiguous(), right=True) - 1, 0, nb - 1)
                    flat = row0[ok] * nb + ib
                    x, ww = (mass - M0_J)[ok], w[ok]
                    a = acc[t]
                    a[:, 0].index_add_(0, flat, ww)
                    a[:, 1].index_add_(0, flat, ww * x)
                    a[:, 2].index_add_(0, flat, ww * x * x)
                    if t == w2_for:
                        acc2.index_add_(0, flat, ww * ww)
                        if count:
                            _count(pop, sl, ok, w, n)
                off += n
                del sl
        GG.free(m)
        TT.STATE["last"] = None
        del P, w1
        torch.cuda.empty_cache()
        if log:
            tl("J/psi block %d, %d pairs, %d variants, %.0f s" % (bi, n_pool, len(V), time.time() - t0))
    idx = [cells.index(c) for c in CELLS_J]
    return ({t: a.reshape(nc, nb, 3).cpu().numpy()[idx] for t, a in acc.items()}, acc2.reshape(nc, nb).cpu().numpy()[idx],
            pop.view(2, len(ZCOUNT)).cpu().numpy(), np.asarray(s["edges"], dtype=np.float64))
