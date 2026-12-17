# -*- coding: utf-8 -*-
"""The model of the phi rows: window sums per cell and sub-cell at any theta (probe; GPU).

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.

What it is.  The model of candidate B' (probes/2026-12-04_twelve_parameters_under_the_rule: the kernel without the
simulated map, the twelve-parameter correction layer, the direction term with the lever arm fixed; Z pool weighted
by A x T x U; J/psi pool weighted by W1 x the opening-angle table x the pass probability, trigger steps on the
reconstructed pT), evaluated exactly at a list of theta on the same kernel draws, in one streaming pass.  The passes
copy the loops of probes/2026-12-04_remaining_nonclosure/rn_z_shape.py (model_pass) and of
probes/2026-12-04_stretch_function/sf_core.py (j_pass with the plain family).  The one thing that is new: the
fine index b of the frozen driver (task_book/G3_payload/g3fit3_gpu.py, chunk_entries)

    b = (cell row * 12 + phi bin of the positive muon) * n_classes + class

is kept instead of being divided down to the cell.  phi bin and class are the frozen driver's own (reconstructed
phi of the positive muon, 12 bins; class = 2 x group(mu+) + group(mu-) by reconstructed |eta|, Z only).

Per variant (a theta), per cell and sub-cell, inside the frozen window (Z 81 to 101 GeV, J/psi 2.95 to 3.25 GeV):
    sum w, w x, w x^2, w x^3, w x^4, w q, w q^2, w x q, w x^2 q        x = m - m_res, q = 1/pT(mu+) - 1/pT(mu-)
(the frozen driver's sums; corrected pT), and per cell the sum of w per mass bin of the background layer's binning
(the window's share of the cell's yield).  For one named variant also the same nine sums with w^2 (the model's own
sampling error) and the sum of w per sub-cell and mass bin (diagnostics).

Not in the model, and said so: the phi bin is that of the kernel's reconstructed phi; the direction term turns the
stored phi by about 1e-3 rad at most, against bins of 0.52 rad, and that turn is not applied to the bin index.

Known answers (written before the first run, 2026-12-04):
  KE1  Z, two thetas (B' self-consistent, and the same with c_g0, s_g0, c_g1, s_g1 = +3e-4, -5e-4, +2e-3, -1e-3):
       summed over sub-cells, the window's sum w, sum w m, sum w m^2 and the full-range sum w of each of the six
       cells equal the trusted engine's (zt_build_ref.E.run, spec ATU.none.all: n_win, sum_m, sum_m2, n_tot) to
       1e-9 relative.
  KE2  J/psi, the same two thetas: summed over sub-cells, sum w (full range), window sum w, sum w m, sum w m^2,
       sum w q, sum w q^2 of each of the eight cells equal tp_engine.run's (spec W1.after.all) to 1e-9 relative
       (the two q sums: 1e-9 of sum w |q|-scale, taken as 1e-9 x 0.05 x sum w).
  KE3  the sums with w^2, with every weight set to 1 by hand, equal the sums with w (a unit test of the second
       accumulator; run on the first Z chunk only).
Predictions (written before the first run; probability):
  PE1 (0.7)  Z: the model's share of each populated (cell, class) in its cell's window agrees with the data's
             (pr_data.npz, no background subtracted) to 0.02 absolute.
  PE2 (0.6)  the model's share per phi bin inside a (cell, class) is flat to 3 percent (largest relative deviation
             from 1/12) for the Z and to 5 percent for the J/psi: the model has no phi-dependent efficiency.
  PE3 (0.6)  one pass over both pools with 25 thetas takes less than 6 minutes.
usage (no arguments; a module of the fit library reads sys.argv[1] at import)
  PR_WHAT=ka     python -B pr_engine.py     the known answers and predictions above  -> pr_engine_ka.json
  PR_WHAT=smoke  python -B pr_engine.py     two thetas, one J/psi block, timing only
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
TP = os.path.join(PROBES, "2026-12-04_twelve_parameters_under_the_rule")
sys.path.insert(0, TP)
sys.path.insert(0, HERE)
os.environ.setdefault("TP_MODE", "real")
sys.stdout.reconfigure(encoding="utf-8")
import tp_build as B  # noqa: E402  (sets the paths of the engines)
import torch  # noqa: E402

F64 = torch.float64
PER = {"Z": 48, "J": 12}
M0 = {"Z": 91.1876, "J": 3.0969}
WIN = {"Z": (81.0, 101.0), "J": (2.95, 3.25)}
CELLS_J = (2, 3, 7, 8, 12, 13, 17, 18)
NCH = 9
J = lambda p: json.load(open(p, encoding="utf-8"))
tl = lambda m: print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)
E = {}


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
    E.update(ZB=ZB, JB=JB, TE=TE, GG=GG, KB=KB, TT=TT, dev=GG.S["dev"])
    return E


def _nine(w, x, q):
    return torch.stack([w, w * x, w * x * x, w * x ** 3, w * x ** 4, w * q, w * q * q, w * x * q, w * x * x * q], dim=1)


def z_pass(thetas, centre=None, unit_test=False):
    """{name: theta12} -> {name: {"win": (6, 48, 9), "hist": (6, 60)}}, extras of `centre`, the six cells."""
    init()
    GG, ZB, KB, dev = E["GG"], E["ZB"], E["KB"], E["dev"]
    pars = {t: GG.G.par4(np.asarray(v, float)) for t, v in thetas.items()}
    pool, W, nf = ZB.build_pool()
    s = KB.BL.SETUP["Z"]
    cells, nb = [int(c) for c in s["cells"]], 60
    nc, per = len(cells), PER["Z"]
    acc = {t: torch.zeros(nc * per, NCH, dtype=F64, device=dev) for t in pars}
    hist = {t: torch.zeros(nc * nb, dtype=F64, device=dev) for t in pars}
    acc2 = torch.zeros(nc * per, NCH, dtype=F64, device=dev)
    sub = torch.zeros(nc * per * nb, dtype=F64, device=dev)
    ent = torch.zeros(nc * per, dtype=F64, device=dev)
    P = GG.pool_to_device(pool)
    m = GG.make_model("Z", P, np.arange(int(pool["n"]), dtype=np.int64), [int(v) for v in ZB.SEED], n_rep=1, weights=None)
    wt = torch.as_tensor(np.ascontiguousarray(W["ATU"]), device=dev)
    off, test = 0, None
    with torch.no_grad():
        for ci, ch in enumerate(m["chunks"]):
            n = int(ch["n"])
            w = wt[off:off + n]
            for t, par in pars.items():
                b, mass, p1, p2 = GG.chunk_entries("Z", ch, par)
                ok = (b >= 0) & (mass >= 60.0) & (mass < 120.0)
                row = torch.div(b, per, rounding_mode="floor")
                ib = torch.clamp(torch.floor(mass - 60.0).long(), 0, nb - 1)
                hist[t].index_add_(0, (row * nb + ib)[ok], w[ok])
                inw = ok & (mass >= WIN["Z"][0]) & (mass < WIN["Z"][1])
                q = torch.where(ch["pos1"], 1.0 / p1 - 1.0 / p2, 1.0 / p2 - 1.0 / p1)
                bi, wi, xi, qi = b[inw], w[inw], (mass - M0["Z"])[inw], q[inw]
                acc[t].index_add_(0, bi, _nine(wi, xi, qi))
                if t == centre:
                    acc2.index_add_(0, bi, _nine(wi * wi, xi, qi))
                    sub.index_add_(0, (b * nb + ib)[ok], w[ok])
                    ent.index_add_(0, bi, torch.ones_like(wi))
                    if unit_test and ci == 0:
                        one = torch.ones_like(wi)
                        a1 = torch.zeros(nc * per, NCH, dtype=F64, device=dev).index_add_(0, bi, _nine(one, xi, qi))
                        a2 = torch.zeros(nc * per, NCH, dtype=F64, device=dev).index_add_(0, bi, _nine(one * one, xi, qi))
                        test = float((a1 - a2).abs().max())
            off += n
            if unit_test and ci == 0 and len(pars) == 1:
                break
    GG.free(m)
    E["TT"].STATE["last"] = None
    del P, wt
    torch.cuda.empty_cache()
    out = {t: {"win": acc[t].view(nc, per, NCH).cpu().numpy(), "hist": hist[t].view(nc, nb).cpu().numpy()} for t in pars}
    extra = {"w2": acc2.view(nc, per, NCH).cpu().numpy(), "subhist": sub.view(nc, per, nb).cpu().numpy(), "entries": ent.view(nc, per).cpu().numpy(),
             "unit_test": test}
    return out, extra, cells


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


def j_pass(thetas, centre=None, nblocks=None, log=False):
    """{name: theta12} -> {name: {"win": (8, 12, 9), "hist": (8, 95)}}, extras of `centre`, the eight cells."""
    j_setup()
    GG, TE, KB, TT, dev = E["GG"], E["TE"], E["KB"], E["TT"], E["dev"]
    pars = {t: GG.G.par4(np.asarray(v, float)) for t, v in thetas.items()}
    s = KB.BL.SETUP["J"]
    cells = [int(c) for c in KB.BL.ALL_J]
    nc, per = len(cells), PER["J"]
    edges = torch.as_tensor(np.asarray(s["edges"], dtype=np.float64), device=dev)
    nb = edges.numel() - 1
    lo_m, hi_m = float(s["edges"][0]), float(s["edges"][-1])
    ded = torch.as_tensor(np.asarray(TE.OPT["dtable"]["edges"], dtype=np.float64), device=dev)
    dtab = torch.ones(nc, ded.numel() - 1, dtype=F64, device=dev)
    for c_, v_ in TE.OPT["dtable"]["T"].items():
        dtab[cells.index(int(c_))] = torch.as_tensor(np.asarray(v_, dtype=np.float64), device=dev)
    acc = {t: torch.zeros(nc * per, NCH, dtype=F64, device=dev) for t in pars}
    hist = {t: torch.zeros(nc * nb, dtype=F64, device=dev) for t in pars}
    acc2 = torch.zeros(nc * per, NCH, dtype=F64, device=dev)
    sub = torch.zeros(nc * per * nb, dtype=F64, device=dev)
    ent = torch.zeros(nc * per, dtype=F64, device=dev)
    t0 = time.time()
    for bi_, (pool, extras, seedlist) in enumerate(E["jblocks"]()):
        if nblocks is not None and bi_ >= nblocks:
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
                dgen = torch.as_tensor(TT.get_pre(ch)["d_gen"], device=dev)
                tbin = torch.bucketize(dgen, ded[1:-1].contiguous(), right=True)
                for t, par in pars.items():
                    b, mass, p1, p2 = GG.chunk_entries("J", ch, par)
                    lo_r, hi_r = torch.minimum(p1, p2), torch.maximum(p1, p2)
                    ok = (b >= 0) & (mass >= lo_m) & (mass < hi_m) & (lo_r >= TE.STEP_LO) & (hi_r >= TE.STEP_HI)
                    row0 = torch.div(b, per, rounding_mode="floor")
                    w = w1[off:off + n] * dtab[row0.clamp(min=0), tbin] * eps
                    ib = torch.clamp(torch.searchsorted(edges, mass.contiguous(), right=True) - 1, 0, nb - 1)
                    hist[t].index_add_(0, (row0 * nb + ib)[ok], w[ok])
                    inw = ok & (mass >= WIN["J"][0]) & (mass < WIN["J"][1])
                    q = torch.where(ch["pos1"], 1.0 / p1 - 1.0 / p2, 1.0 / p2 - 1.0 / p1)
                    bi, wi, xi, qi = b[inw], w[inw], (mass - M0["J"])[inw], q[inw]
                    acc[t].index_add_(0, bi, _nine(wi, xi, qi))
                    if t == centre:
                        acc2.index_add_(0, bi, _nine(wi * wi, xi, qi))
                        sub.index_add_(0, (b * nb + ib)[ok], w[ok])
                        ent.index_add_(0, bi, torch.ones_like(wi))
                off += n
        GG.free(m)
        TT.STATE["last"] = None
        del P, w1
        torch.cuda.empty_cache()
        if log:
            tl("J/psi block %d, %d pairs, %d thetas, %.0f s" % (bi_, n_pool, len(pars), time.time() - t0))
    idx = [cells.index(c) for c in CELLS_J]
    out = {t: {"win": acc[t].view(nc, per, NCH).cpu().numpy()[idx], "hist": hist[t].view(nc, nb).cpu().numpy()[idx]} for t in pars}
    extra = {"w2": acc2.view(nc, per, NCH).cpu().numpy()[idx], "subhist": sub.view(nc, per, nb).cpu().numpy()[idx],
             "entries": ent.view(nc, per).cpu().numpy()[idx]}
    return out, extra, list(CELLS_J)


def run(thetas, centre=None, nblocks=None, log=False):
    """Both resonances.  -> {"Z": {name: {...}}, "J": {name: {...}}, "extra": {"Z": .., "J": ..}, "wall_s"}"""
    t0 = time.time()
    z, ze, zc = z_pass(thetas, centre)
    tz = time.time() - t0
    j, je, jc = j_pass(thetas, centre, nblocks, log)
    return {"Z": z, "J": j, "extra": {"Z": ze, "J": je}, "cells": {"Z": zc, "J": jc}, "wall_s": time.time() - t0, "wall_z": tz}


# ------------------------------------------------------------------------------------------------ known answers
def _ka():
    inp = J(os.path.join(HERE, "pr_inputs.json"))
    xin = np.load(os.path.join(HERE, "pr_inputs.npz"))
    th0 = np.array(xin["x"][:12], float)
    th1 = th0.copy()
    th1[[2, 3, 8, 9]] = [3e-4, -5e-4, 2e-3, -1e-3]
    th = {"t0": th0, "t1": th1}
    init()
    ZB, TE, GG = E["ZB"], E["TE"], E["GG"]
    rel = lambda a, b: float(abs(a - b) / max(abs(b), 1e-300))
    out = {"label": "probe; known answers of the phi-row engine", "thetas": {k: v.tolist() for k, v in th.items()}}
    # ---- Z
    t0 = time.time()
    z, ze, zc = z_pass(th, "t0", unit_test=True)
    tz = time.time() - t0
    pool, W, nf = ZB.build_pool()
    trusted = ZB.E.run([(pool, W, ZB.SEED, None)], th, {k: ["ATU.none.all"] for k in th})
    worst = 0.0
    for t in th:
        for i, c in enumerate(zc):
            a = z[t]["win"][i].sum(axis=0)
            mine = (a[0], a[1] + M0["Z"] * a[0], a[2] + 2 * M0["Z"] * a[1] + M0["Z"] ** 2 * a[0], z[t]["hist"][i].sum())
            tr = trusted[(t, "ATU.none.all")][int(c)]
            worst = max(worst, max(rel(u, v) for u, v in zip(mine, (tr["n_win"], tr["sum_m"], tr["sum_m2"], tr["n_tot"]))))
    out["KE1"] = {"largest_relative_difference": worst, "pass": bool(worst < 1e-9)}
    out["KE3"] = {"largest_difference": ze["unit_test"], "pass": bool(ze["unit_test"] is not None and ze["unit_test"] == 0.0)}
    tl("KE1 %s   KE3 %s   (Z pass %.0f s)" % (json.dumps(out["KE1"]), json.dumps(out["KE3"]), tz))
    # ---- J/psi
    t0 = time.time()
    j, je, jc = j_pass(th, "t0", log=True)
    tj = time.time() - t0
    j_setup()
    tr = TE.run(E["jblocks"](), th, {k: ["W1.after.all"] for k in th})
    worst, worst_q = 0.0, 0.0
    for t in th:
        for i, c in enumerate(jc):
            a = j[t]["win"][i].sum(axis=0)
            r = tr[(t, "W1.after.all")][int(c)]
            names = list(r.keys())
            mine = (j[t]["hist"][i].sum(), a[0], a[1] + M0["J"] * a[0], a[2] + 2 * M0["J"] * a[1] + M0["J"] ** 2 * a[0])
            vals = [r[k] for k in names]
            worst = max(worst, max(rel(u, v) for u, v in zip(mine, vals[:4])))
            worst_q = max(worst_q, abs(a[5] - vals[4]) / (0.05 * a[0]), abs(a[6] - vals[5]) / (0.05 * a[0]))
    out["KE2"] = {"sum_names_of_the_trusted_engine": names, "largest_relative_difference": worst, "largest_q_difference_in_units_of_0.05_sum_w": worst_q,
                  "pass": bool(worst < 1e-9 and worst_q < 1e-9)}
    tl("KE2 %s   (J/psi pass %.0f s)" % (json.dumps(out["KE2"]), tj))
    # ---- predictions on shares
    d = np.load(os.path.join(HERE, "pr_data.npz"))
    wz = (0.5 * (d["edges_Z"][1:] + d["edges_Z"][:-1]) > 81.0) & (0.5 * (d["edges_Z"][1:] + d["edges_Z"][:-1]) < 101.0)
    wj = (0.5 * (d["edges_J"][1:] + d["edges_J"][:-1]) > 2.95) & (0.5 * (d["edges_J"][1:] + d["edges_J"][:-1]) < 3.25)
    dz = d["os_Z"][:, :, wz, 0].sum(axis=2).reshape(6, 12, 4)
    mz = z["t0"]["win"][:, :, 0].reshape(6, 12, 4)
    cls_d, cls_m = dz.sum(axis=1) / dz.sum(axis=(1, 2))[:, None], mz.sum(axis=1) / mz.sum(axis=(1, 2))[:, None]
    pop = dz.sum(axis=1) >= 1200
    pop[5] = False
    out["PE1"] = {"data": cls_d[:5].tolist(), "model": cls_m[:5].tolist(), "largest_difference": float(np.abs(cls_d - cls_m)[pop].max()),
                  "pass": bool(np.abs(cls_d - cls_m)[pop].max() < 0.02)}
    flat_z = float(np.max(np.abs(mz / mz.sum(axis=1, keepdims=True) * 12 - 1)[np.broadcast_to(pop[:, None, :], mz.shape)]))
    mj = j["t0"]["win"][:, :, 0]
    flat_j = float(np.max(np.abs(mj / mj.sum(axis=1, keepdims=True) * 12 - 1)))
    dj = d["os_J"][:, :, wj, 0].sum(axis=2)
    out["PE2"] = {"Z_largest_relative_deviation": flat_z, "J_largest_relative_deviation": flat_j, "pass": bool(flat_z < 0.03 and flat_j < 0.05),
                  "data_J_largest_relative_deviation": float(np.max(np.abs(dj / dj.sum(axis=1, keepdims=True) * 12 - 1))),
                  "data_Z_largest_relative_deviation": float(np.max(np.abs(dz / dz.sum(axis=1, keepdims=True) * 12 - 1)[np.broadcast_to(pop[:, None, :], dz.shape)]))}
    out["timing"] = {"Z_two_thetas_s": tz, "J_two_thetas_s": tj}
    np.savez(os.path.join(HERE, "pr_engine_ka.npz"), z_t0=z["t0"]["win"], z_t1=z["t1"]["win"], j_t0=j["t0"]["win"], j_t1=j["t1"]["win"],
             z_hist=z["t0"]["hist"], j_hist=j["t0"]["hist"], z_w2=ze["w2"], j_w2=je["w2"], z_sub=ze["subhist"], j_sub=je["subhist"],
             z_ent=ze["entries"], j_ent=je["entries"])
    json.dump(out, open(os.path.join(HERE, "pr_engine_ka.json"), "w", encoding="utf-8"), indent=1)
    tl("PE1 %s" % json.dumps({k: v for k, v in out["PE1"].items() if k in ("largest_difference", "pass")}))
    tl("PE2 %s" % json.dumps(out["PE2"]))


def _smoke():
    xin = np.load(os.path.join(HERE, "pr_inputs.npz"))
    th0 = np.array(xin["x"][:12], float)
    th = {"t%d" % i: th0 for i in range(int(os.environ.get("PR_NTHETA", "2")))}
    t0 = time.time()
    z, ze, zc = z_pass(th, "t0")
    tz = time.time() - t0
    t0 = time.time()
    j, je, jc = j_pass(th, "t0", nblocks=1, log=True)
    tl("smoke: %d thetas, Z %.0f s, one J/psi block %.0f s; Z window sum w %s" % (len(th), tz, time.time() - t0, z["t0"]["win"][:, :, 0].sum(axis=1).round(0).tolist()))


if __name__ == "__main__":
    {"ka": _ka, "smoke": _smoke}[os.environ.get("PR_WHAT", "smoke")]()
