# -*- coding: utf-8 -*-
"""Model templates of the held-out interpolation probe (probe, sandbox seeds; numbers are not results).

One resonance line (env HO_LINE = Jpsi | psi2S | Y1S | Y2S | Y3S | Z, HO_MODE = smoke | real) goes through the frozen kernel
in blocks of ~5M pairs.  Per block two kernel passes with the same random draws: map ON (variants V0, V1) and map OFF
(V2 and one variant per field file).  Variants:
  V0   kernel as is (simulated phi map on), theta = 0
  V1   map on, theta = kbase3.json "theta"
  V2   map OFF, theta = kbase3 with c, s (indices 2,3,8,9) = 0, plus per-muon fields  r' += E[cell] + q (pT/45) O[cell]
       (cell of the GENERATOR eta, phi; corrected muons only, as nc_chain).  One variant per field file (HO_FIELDS in ho_common).
Output D:/otus_program_data/probe_cache/heldout_2026-12-03/ho_<line>.npz : hist[variant] = (2, nrow, NPT, nfine)
(sum w, sum w^2) by reconstructed pair pT bin and fine mass bin; plus ho_<line>.json (known answers).
Selection: exactly two muons (the pool's pairs), pT > 3.5, |eta| < 2.4 and the cell grid via the kernel's chunk logic;
onia: soft corrected pT >= 8, hard >= 13 (corrected pT, as the J/psi probe 'after').  Z: no step.
Pools: J/psi = JPG2 W1 weights (jtc_engine.blocks_from_files); psi(2S) = PSI2S, v2 recipe, W1-style weights (steps after
the kernel) ; Upsilon lines = UPS*S gun files, unit weights (pT reweighting is done later, in ho_fit.py); Z = ZTG1-r
part files with A x T x U weights (zt_build_ref.build_pool).
Known answers written before the run:
  KA0  my entries() with no field equals g3fit3_gpu.chunk_entries bit for bit (mass, pT), on one chunk.
  KA1  generator-level mass of the line's pairs, built from the pool arrays with no kernel: median within 1 MeV of the pole
       (J/psi, psi(2S), Upsilon lines; not Z because the pool is the truth sample with a lineshape: Z is checked within 50 MeV).
"""
import glob
import json
import os
import sys
import time

os.environ.setdefault("G3FIT3_GPU_PIECE", "1000000")
os.environ.setdefault("ZT_MODE", os.environ.get("HO_MODE", "smoke"))
os.environ.setdefault("JTC_MODE", os.environ.get("HO_MODE", "smoke"))
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ho_common as H  # noqa: E402

PROBES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_jpsi_table_cut_after_kernel"))
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_tables_at_solution"))
import jtc_engine as E  # noqa: E402  (sets up sys.path for kbackend, g3fit3_gpu, ...)
import torch  # noqa: E402

C = E.C
import g3fit3_gpu as GG  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
LINE = os.environ.get("HO_LINE", "Jpsi")
MODE = os.environ.get("HO_MODE", "smoke")
SMOKE = MODE == "smoke"
KB3 = json.load(open(os.path.join(PROBES, "2026-12-03_fit_v2", "kbase3.json"), encoding="utf-8"))
THETA1 = np.array(KB3["theta"], float)
THETA2 = THETA1.copy()
THETA2[[2, 3, 8, 9]] = 0.0
FIELD_FILES = {"honest": os.path.join(PROBES, "2026-12-03_network_chain", "nc_gn_honest_data.npz"),
               "net": os.path.join(PROBES, "2026-12-03_network_chain", "nc_full_data_fields.npz")}
CENTRED = os.environ.get("HO_CENTRED") == "1"   # add-on run: only the centred-field variants V2c, V2c_net, V2c_joint (file ho_<line>_centred.npz)
CDIR = os.path.join(PROBES, "2026-12-03_network_joint", "fields_centred")
CFILES = {"V2c": "zonly_finegrid.npz", "V2c_net": "zonly_network.npz", "V2c_joint": "joint_finegrid.npz"}
if os.environ.get("HO_FIELD_EXTRA"):
    FIELD_FILES["extra"] = os.environ["HO_FIELD_EXTRA"]
REG = {"Jpsi": "Jpsi", "psi2S": "psi2S", "Y1S": "Ups", "Y2S": "Ups", "Y3S": "Ups", "Z": "Z"}[LINE]
RES = "Z" if LINE == "Z" else "J"
GUN = {"Jpsi": "JPG2", "psi2S": "PSI2S", "Y1S": "UPS1S", "Y2S": "UPS2S", "Y3S": "UPS3S"}
STEPS = (8.0, 13.0)
MSCALE = float(os.environ.get("HO_MSCALE", "1.0"))   # KA2b: reconstructed masses multiplied by this (default 1)


def tl(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


# ------------------------------------------------------------------------------------------------ entries
def entries(ch, par, E_t=None, O_t=None):
    """GG.chunk_entries with optional per-muon fields added to the corrected residual.  Returns (b, m, p1, p2, cdphi)."""
    f, n = GG.S["f"], ch["n"]
    r = ch["r"]
    g = GG.group4(ch["eta"])
    pick = lambda name: GG.t(np.concatenate([np.asarray(par[name], dtype=np.float64), [0.0]]))[g]
    ptd, ph = ch["pt"].to(torch.float64), ch["phi"].to(torch.float64)
    x = ch["q"].to(torch.float64) * ptd / f.PT_REF
    shift = x * (pick("c") * torch.cos(ph) + pick("s") * torch.sin(ph) + pick("d")) + pick("a") - pick("eps") / ptd
    rp = torch.where(g < 4, ch["center"] + (1.0 + pick("kappa")) * (r - ch["center"]) + shift, r)
    if E_t is not None:
        eg = ch["eta"].to(torch.float64)
        row = torch.clamp(((eg + 2.4) * 10.0).to(torch.int64), 0, 47)
        col = torch.clamp(((ph + np.pi) * (96 / (2.0 * np.pi))).to(torch.int64), 0, 95)
        inside = g < 4
        rp = rp + torch.where(inside, E_t[row, col], torch.zeros_like(rp)) + torch.where(inside, x * O_t[row, col], torch.zeros_like(rp))
    good = (r > -1.5) & (rp > -1.0)
    pt = ch["gpt"] / (1.0 + torch.where(good, rp, torch.zeros_like(rp)))
    p1, p2 = pt[:n], pt[n:]
    ae = ch["eta_r"].abs()
    a1, a2 = ae[:n], ae[n:]
    pbar, abar = 0.5 * (p1 + p2), 0.5 * (a1 + a2)
    ee, pe = GG.S["eta_edges"], GG.S["pt_edges"]
    ieta = torch.searchsorted(ee, abar.contiguous(), right=True) - 1
    ipt = torch.searchsorted(pe, pbar.contiguous(), right=True) - 1
    valid = ((p1 > GG.S["pt_min"]) & (p2 > GG.S["pt_min"]) & (a1 < GG.S["eta_max"]) & (a2 < GG.S["eta_max"])
             & (abar >= ee[0]) & (abar < ee[-1]) & (pbar >= pe[0]) & (pbar < pe[-1]))
    cell = torch.where(valid, ieta * GG.S["n_pt"] + ipt, torch.full_like(ieta, -1))
    row = GG.S["lut"][RES][cell + 1]
    ok = good[:n] & good[n:] & (row >= 0)
    b = torch.where(ok, row, torch.full_like(row, -1))      # the row (cell index in the resonance's cell list)
    ch1, sh = torch.cosh(ch["eta_r"]), torch.sinh(ch["eta_r"])
    mm = f.M_MU * f.M_MU
    e1 = torch.sqrt(p1 * p1 * ch1[:n] ** 2 + mm)
    e2 = torch.sqrt(p2 * p2 * ch1[n:] ** 2 + mm)
    m = torch.sqrt(torch.clamp(2.0 * mm + 2.0 * (e1 * e2 - p1 * p2 * (ch["cdphi"] + sh[:n] * sh[n:])), min=0.0))
    return b, m, p1, p2, ch["cdphi"]


# ------------------------------------------------------------------------------------------------ pools
def gun_files():
    folder = "D:/otus_program_data/" + GUN[LINE]
    n_hi, n_lo = (2, 1) if SMOKE else (int(os.environ.get("HO_NHI", "25")), int(os.environ.get("HO_NLO", "5")))
    if LINE == "Jpsi":
        n_hi, n_lo = (2, 1) if SMOKE else (int(os.environ.get("HO_NHI", "40")), int(os.environ.get("HO_NLO", "10")))
    hi = sorted(glob.glob(os.path.join(folder, "hi_*.bin")))[:n_hi]
    lo = sorted(glob.glob(os.path.join(folder, "lo_*.bin")))[:n_lo]
    return hi, lo


def load_gun(path, rec, is_lo, mult):
    """One gun file -> (pool, weights).  Wide generator-level cuts; no cell cut at generator level."""
    a = np.fromfile(path, dtype=np.float32).reshape(-1, len(C.KC.COLS)).astype(np.float64)
    v = {k: a[:, i] for i, k in enumerate(C.KC.COLS)}
    v["q1"], v["q2"] = -v["q1"], -v["q2"]
    lo_pt, hi_pt = np.minimum(v["pt1"], v["pt2"]), np.maximum(v["pt1"], v["pt2"])
    mw = {"Jpsi": (2.60, 3.55), "psi2S": (3.30, 4.10), "Y1S": (8.5, 11.2), "Y2S": (8.5, 11.2), "Y3S": (8.5, 11.2)}[LINE]
    pre = (v["m"] >= mw[0]) & (v["m"] < mw[1]) & (lo_pt >= 7.0) & (hi_pt >= 12.0)
    v = {k: x[pre] for k, x in v.items()}
    if v["m"].size == 0:
        return None
    if rec is not None:
        d = C.KC.P1.derived(v)
        ok = np.isin(d["cell"], C.KC.P1.ONIA)
        M = {k: x[ok] for k, x in v.items()}
        for k, x in d.items():
            M[k] = x[ok]
        M["mass"] = M["m"]
        w, _ = C.weights_loose(M, rec, "W1")
        keep = np.flatnonzero(w > 0)
        pool = C.KC.pool_of(M, keep)
        w = w[keep]
        pto = M["pt_onium"][keep]
    else:
        keep = np.arange(v["m"].size)
        pool = C.KC.pool_of(v, keep)
        w = np.ones(keep.size)
        pto = v["pt_onium"]
    if is_lo:
        w = np.where(pto < 20.0, w * mult, w)
    return pool, w


def blocks():
    """Yield (pool, w, seedlist) blocks of ~5M pairs with the pairs kept together."""
    seed = int(os.environ.get("HO_SEED", "20261299" if SMOKE else {"Jpsi": 20261301, "psi2S": 20261302, "Y1S": 20261303, "Y2S": 20261304, "Y3S": 20261305, "Z": 20261306}[LINE]))
    if LINE == "Z":
        import zt_build_ref as ZB
        pool, W, nf = ZB.build_pool()
        n = int(pool["n"])
        step = 6_000_000
        # whole-pool block split keeping pairs together
        for bi, lo in enumerate(range(0, n, step)):
            hi_ = min(n, lo + step)
            sub = {"n": hi_ - lo}
            for k in ("q", "pt", "gpt", "eta", "phi"):
                sub[k] = np.concatenate([pool[k][lo:hi_], pool[k][n + lo:n + hi_]])
            yield sub, np.asarray(W["ATU"][lo:hi_], float), [seed, bi]
        return
    rec = None
    if LINE == "Jpsi":
        rec = {k: v for k, v in np.load(C.REC5).items()}
    elif LINE == "psi2S":
        rec = {k: v for k, v in np.load(os.path.join(PROBES, "2026-11-29_psi2s_bg_norm", "v2", "psi2s_weight_recipe.npz")).items()}
    hi, lo = gun_files()
    rho = C.RHO
    mult = (len(lo) * rho + len(hi)) / (len(lo) * rho) if lo else 1.0
    tl("%s: %d hi + %d lo files, multiplier %.3f" % (LINE, len(hi), len(lo), mult))
    buf, bi = [], 0

    def flush():
        nonlocal buf, bi
        pool = {"n": int(sum(p["n"] for p, _ in buf))}
        for k in ("q", "pt", "gpt", "eta", "phi"):
            pool[k] = np.concatenate([p[k][:p["n"]] for p, _ in buf] + [p[k][p["n"]:] for p, _ in buf])
        w = np.concatenate([x for _, x in buf])
        buf = []
        bi += 1
        return pool, w, [seed, bi - 1]

    for path, is_lo in [(p, False) for p in hi] + [(p, True) for p in lo]:
        r = load_gun(path, rec, is_lo, mult)
        if r is None:
            continue
        buf.append(r)
        if sum(p["n"] for p, _ in buf) >= 5_000_000:
            yield flush()
    if buf:
        yield flush()


def pool_mass(pool):
    """Generator-level pair mass from the pool arrays (KA1)."""
    n = pool["n"]
    mm = 0.1056583745 ** 2
    pt1, pt2 = pool["gpt"][:n], pool["gpt"][n:]
    e1 = np.sqrt((pt1 * np.cosh(pool["eta"][:n].astype(float))) ** 2 + mm)
    e2 = np.sqrt((pt2 * np.cosh(pool["eta"][n:].astype(float))) ** 2 + mm)
    px = pt1 * np.cos(pool["phi"][:n].astype(float)) + pt2 * np.cos(pool["phi"][n:].astype(float))
    py = pt1 * np.sin(pool["phi"][:n].astype(float)) + pt2 * np.sin(pool["phi"][n:].astype(float))
    pz = pt1 * np.sinh(pool["eta"][:n].astype(float)) + pt2 * np.sinh(pool["eta"][n:].astype(float))
    return np.sqrt(np.maximum((e1 + e2) ** 2 - px ** 2 - py ** 2 - pz ** 2, 0.0))


# ------------------------------------------------------------------------------------------------ main
def main():
    t0 = time.time()
    GG.setup()
    f = GG.S["f"]
    dev = GG.S["dev"]
    cells = tuple(int(c) for c in f.RES[RES]["cells"])
    nrow = len(cells)
    ed = H.edges(REG, fine=True)
    nf = ed.size - 1
    edt = torch.as_tensor(ed, device=dev)
    pte = torch.as_tensor(H.PTE, device=dev)
    kern = GG.S["kernel"]
    saved = kern.cmap.clone()
    fields = {k: (torch.as_tensor(np.load(p)["E"], dtype=torch.float64, device=dev),
                  torch.as_tensor(np.load(p)["O"], dtype=torch.float64, device=dev)) for k, p in FIELD_FILES.items()}
    variants = {"V0": (True, np.zeros(12), None), "V1": (True, THETA1, None)}
    for k in fields:
        variants["V2_" + k] = (False, THETA2, k)
    if CENTRED:
        fields = {}
        variants = {}
        for vid, fn in CFILES.items():
            z = np.load(os.path.join(CDIR, fn))
            fields[vid] = (torch.as_tensor(z["E"], dtype=torch.float64, device=dev), torch.as_tensor(z["O"], dtype=torch.float64, device=dev))
            variants[vid] = (False, THETA2, vid)
    hist = {v: torch.zeros(2, nrow, H.NPT, nf, dtype=torch.float64, device=dev) for v in variants}
    par = {v: GG.G.par4(variants[v][1]) for v in variants}
    ka = {"ka0": None, "ka1": None}
    sums = {"w": 0.0, "pairs": 0}
    is_onia = RES == "J"
    try:
        for bi, (pool, wv, seedl) in enumerate(blocks()):
            if ka["ka1"] is None:
                mg = pool_mass(pool)
                ka["ka1"] = {"median_gen_mass": float(np.median(mg)), "n": int(mg.size)}
            sums["w"] += float(np.sum(wv))
            sums["pairs"] += int(pool["n"])
            P = GG.pool_to_device(pool)
            wall = torch.as_tensor(np.ascontiguousarray(wv), dtype=torch.float64, device=dev)
            for map_on in (True, False):
                if map_on:
                    kern.cmap.copy_(saved)
                else:
                    kern.cmap.zero_()
                m = GG.make_model(RES, P, np.arange(int(pool["n"]), dtype=np.int64), [int(s) for s in seedl], n_rep=1, weights=None)
                off = 0
                with torch.no_grad():
                    for ch in m["chunks"]:
                        n = int(ch["n"])
                        w = wall[off:off + n]
                        for vid, (mo, th, fld) in variants.items():
                            if mo != map_on:
                                continue
                            Et, Ot = (None, None) if fld is None else fields[fld]
                            b, mass, p1, p2, cd = entries(ch, par[vid], Et, Ot)
                            if ka["ka0"] is None and fld is None and vid == "V1" and not CENTRED:
                                b0, m0, q1_, q2_ = GG.chunk_entries(RES, ch, par[vid])
                                ka["ka0"] = {"max_abs_mass_diff": float((m0 - mass).abs().max()), "max_abs_pt_diff": float(max((q1_ - p1).abs().max(), (q2_ - p2).abs().max())),
                                             "row_equal": bool((torch.div(b0, f.N_PHI * f.N_CLS[RES], rounding_mode="floor").where(b0 >= 0, torch.full_like(b0, -1)) == b).all())}
                            mass = mass * MSCALE
                            ok = (b >= 0) & (mass >= float(ed[0])) & (mass < float(ed[-1]))
                            if is_onia:
                                ok = ok & (torch.minimum(p1, p2) >= STEPS[0]) & (torch.maximum(p1, p2) >= STEPS[1])
                            ptp = torch.sqrt(torch.clamp(p1 * p1 + p2 * p2 + 2.0 * p1 * p2 * cd, min=0.0))
                            ipt = torch.clamp(torch.searchsorted(pte, ptp.contiguous(), right=True) - 1, 0, H.NPT - 1)
                            im = torch.clamp(torch.searchsorted(edt, mass.contiguous(), right=True) - 1, 0, nf - 1)
                            flat = ((b * H.NPT + ipt) * nf + im)[ok]
                            ww = w[ok]
                            h = hist[vid]
                            h[0].view(-1).index_add_(0, flat, ww)
                            h[1].view(-1).index_add_(0, flat, ww * ww)
                        off += n
                GG.free(m)
            del P, wall
            torch.cuda.empty_cache()
            tl("block %d, %d pairs, %.0f s" % (bi, pool["n"], time.time() - t0))
    finally:
        kern.cmap.copy_(saved)
    os.makedirs(H.CACHE, exist_ok=True)
    tag = ("_centred" if CENTRED else "") + ("_scale" if MSCALE != 1.0 else "") + ("_smoke" if SMOKE else "")
    np.savez_compressed(os.path.join(H.CACHE, "ho_%s%s.npz" % (LINE, tag)), cells=np.array(cells), edges=ed, ptedges=H.PTE,
                        variants=np.array(list(variants)), **{v: hist[v].cpu().numpy() for v in variants})
    out = {"line": LINE, "mode": MODE, "cells": list(cells), "variants": list(variants), "known_answers": ka, "pairs": sums["pairs"],
           "weight_sum": sums["w"], "theta_V1": THETA1.tolist(), "wall_s": time.time() - t0,
           "totals": {v: float(hist[v][0].sum()) for v in variants}}
    json.dump(out, open(os.path.join(HERE, "ho_model_%s%s.json" % (LINE, tag)), "w"), indent=1)
    tl(json.dumps({k: out[k] for k in ("known_answers", "totals", "wall_s")}))


if __name__ == "__main__":
    main()
