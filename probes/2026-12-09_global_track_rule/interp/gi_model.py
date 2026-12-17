# -*- coding: utf-8 -*-
"""Model templates of the Z and Upsilon lines with the pass weight of the rule "both muons have a global track" (probe; GPU).

Label: probe; exploratory numbers, not results.  Variant of probes/2026-12-04_network_interpolation/ni_model.py: same pools,
weights, blocks, kernel seeds (so the draws are those of 12-04), same chain; the helpers rows_of / kn0 are imported from it.
Lines Z, Y1S, Y2S, Y3S (new pass weights) and Jpsi, psi2S (rebuilt with the new fields; data and pass treatment exactly as 12-04: ni_pass_table.json, ds_pass map; variants V0 V1 V1p N N_alt N_nopass; the Z/Upsilon switches do not touch them; KG1 compares N, N_alt, N_nopass, V1p with the 12-04 cache to 1e-6).

Environment
  GI_LINE     Z | Y1S | Y2S | Y3S                        (required)
  GI_MODE     smoke | real                                 (default smoke)
  GI_TAG      output tag, e.g. "_p1"; the files are gi_<line><tag>[_smoke].npz in
              D:/otus_program_data/probe_cache/global_track_rule_2026-12-09/ and gi_model_<line><tag>.json here (default "_gi")
  GI_FIELDS   fields file for the network model N (default: probes/2026-12-04_scale_prior/sp_fields.npz, the 12-04 file)
  GI_KEY      key in that file (default wide_n2p0, the key of the 12-04 main model N)
  GI_PASS_Z   1 | 0   pass weight on the Z (default 1)
  GI_PASS_UPS 1 | 0   pass weight on the Upsilon lines (default 1)
Variants (each is a weighted histogram pair [w, w^2] of the same layout as ni_<line>.npz)
  V0, V1   as 12-04 (kernel map on; theta = 0, theta = kbase3), unweighted
  V1p      V1 times the pass weight (if the switch for the line is off: identical to V1)
  N        fields (GI_FIELDS, GI_KEY), direction term "all", times the pass weight (switch off: identical to 12-04's N)
  Nnp      the same fields, never weighted (control; with default fields it must equal 12-04's N)
Pass weight
  Z        pair_pass(map, pt_pos, eta_pos, pt_neg, eta_neg) at the GENERATED (post-FSR) pT and eta of the pair's muons
           (pre["gpt_*"], pre["eg_*"] of ni_core.prep; the same generated quantities the charmonium weights of ni_model use)
  Upsilon  the 16 numbers "observed" of gt_pass.json "Upsilon1S" by the pair's row (cell of the corrected pT, as ni_model's table
           for the psi(2S)) and the sign of D = phi(mu-) - phi(mu+) (generated phi, wrapped; D >= 0 is "D>0"); all three lines
           take the Y1S numbers (the 2S and 3S are reported, not judged); no clipping beyond [0, 1], no error-based fallback
Known answers
  KN0, KN1  as ni_model (kernel identity; V0, V1 equal 12-04's stored histograms to 1e-6)
  KG1       Nnp equals the 12-04 N histogram of ni_<line>.npz to 1e-6 of the largest bin (only when GI_FIELDS / GI_KEY are the defaults)
  KG2       with both switches off V1p == V1 and N == Nnp exactly (checked at the end of every run from the histograms)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GT = os.path.dirname(HERE)
PROBES = os.path.dirname(GT)
NI_DIR = os.path.join(PROBES, "2026-12-04_network_interpolation")
LINE = os.environ.get("GI_LINE", "")
MODE = os.environ.get("GI_MODE", "smoke")
if LINE not in ("Z", "Y1S", "Y2S", "Y3S", "Jpsi", "psi2S"):
    raise SystemExit("GI_LINE must be Z, Y1S, Y2S, Y3S, Jpsi or psi2S")
os.environ["NI_LINE"], os.environ["NI_MODE"] = LINE, MODE
for _p in (GT, NI_DIR):
    sys.path.insert(0, _p)
import ni_model as NM  # noqa: E402   (sets up the same environment as 12-04; main() is not run)
import ni_core as NI  # noqa: E402
import gt_common as G  # noqa: E402

HM, H, GG, torch = NM.HM, NM.H, NM.GG, NM.torch
SMOKE, RES, REG = NM.SMOKE, NM.RES, NM.REG
TAG = os.environ.get("GI_TAG", "_gi")
SUFFIX = TAG + ("_smoke" if SMOKE else "")
CACHE = "D:/otus_program_data/probe_cache/global_track_rule_2026-12-09"
DEF_FIELDS = os.path.join(PROBES, "2026-12-04_scale_prior", "sp_fields.npz")
FIELDS = os.environ.get("GI_FIELDS", DEF_FIELDS)
KEY = os.environ.get("GI_KEY", "wide_n2p0")
IS_Z = LINE == "Z"
IS_CHARM = LINE in ("Jpsi", "psi2S")
# the charmonium lines are rebuilt with their 12-04 data and pass treatment (ni_model.py); the Z / Upsilon switches do not touch them
PASS_ON = True if IS_CHARM else os.environ.get("GI_PASS_Z" if IS_Z else "GI_PASS_UPS", "1") == "1"
F64 = torch.float64
MAP_NPZ = os.path.join(GT, "gt_pass_map.npz")
PASS_JSON = os.path.join(GT, "gt_pass.json")


def ups_table(cells):
    """[2, nrow + 1] pass table of the Upsilon lines: row 0 = D < 0, row 1 = D > 0, last column serves b = -1 (weight 1)."""
    d = json.load(open(PASS_JSON, encoding="utf-8"))["Upsilon1S"]
    tab = np.ones((2, len(cells) + 1))
    for k, c in enumerate(cells):
        if "Y1S cell %d D<0" % c not in d:             # cells 1, 6, 11, 16: empty above the trigger steps, weight irrelevant
            continue
        tab[0, k] = np.clip(d["Y1S cell %d D<0" % c]["observed"], 0.0, 1.0)
        tab[1, k] = np.clip(d["Y1S cell %d D>0" % c]["observed"], 0.0, 1.0)
    return tab


def pass_info(pre, T, pmap, charm=None):
    """Per-chunk quantities of the pass weight (Z: the pair probability; Upsilon: the sign of D; charmonium: both, as ni_model)."""
    if IS_CHARM:
        P, pnet, psc = charm
        g = lambda k: pre[k].cpu().numpy()
        return {"eps": T(P.predict(pnet, P.features(pre["d_gen"], g("gpt_p"), g("gpt_n"), g("eg_p"), g("eg_n"), psc))),
                "dpos": torch.as_tensor((pre["d_gen"] >= 0).astype(np.int64), device=pre["gpt_p"].device)}
    if IS_Z:
        g = lambda k: pre[k].cpu().numpy()
        return {"eps": T(G.pair_pass(pmap, g("gpt_p"), g("eg_p"), g("gpt_n"), g("eg_n")))}
    return {"dpos": torch.as_tensor((pre["d_gen"] >= 0).astype(np.int64), device=pre["gpt_p"].device)}


def pass_weight(info, b, tab, kind=None):
    """kind (charmonium only): 'map' = the J/psi map's probability, 'table' = ni_pass_table.json by row and sign of D."""
    if IS_CHARM:
        return info["eps"] if kind == "map" else tab[info["dpos"], b]
    return info["eps"] if IS_Z else tab[info["dpos"], b]


def charm_table(cells, dev):
    tb = json.load(open(os.path.join(NI_DIR, "ni_pass_table.json"), encoding="utf-8"))
    rr = tb["resonances"][LINE]
    tab = torch.ones(2, len(cells) + 1, dtype=F64, device=dev)
    for k, c in enumerate(tb["cells"]):
        if c in cells:
            tab[0, cells.index(c)], tab[1, cells.index(c)] = rr["used_D_negative_by_cell"][k], rr["used_D_positive_by_cell"][k]
    return tab


def main():
    t0 = time.time()
    GG.setup()
    f, dev = GG.S["f"], GG.S["dev"]
    T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=F64, device=dev)
    cells = tuple(int(c) for c in f.RES[RES]["cells"])
    nrow = len(cells)
    ed = H.edges(REG, fine=True)
    nf = ed.size - 1
    edt, pte = torch.as_tensor(ed, device=dev), torch.as_tensor(H.PTE, device=dev)
    kern = GG.S["kernel"]
    saved = kern.cmap.clone()
    maps = NI.load_map(NM.MAP_JSON)
    fz = np.load(FIELDS)
    if KEY not in fz.files:
        raise SystemExit("key %s not in %s" % (KEY, FIELDS))
    x_net = T(fz[KEY])
    par = {"V0": GG.G.par4(np.zeros(12)), "V1": GG.G.par4(HM.THETA1)}
    names = ["V0", "V1", "V1p", "N", "Nnp"] if not IS_CHARM else ["V0", "V1", "V1p", "N", "N_alt", "N_nopass"]
    hist = {v: torch.zeros(2, nrow, H.NPT, nf, dtype=F64, device=dev) for v in names}
    pmap = G.load_map(MAP_NPZ) if IS_Z else None
    charm = None
    if IS_CHARM:
        import ds_pass as P
        pnet, psc = P.load_net(os.path.join(NM.DS, "ds_pass_net.pt"))
        charm = (P, pnet, psc)
        tab = charm_table(cells, dev)
        K0, K1 = NM.PASS_KINDS
    else:
        tab = T(ups_table(cells)) if not IS_Z else None

    def fill(h, b, mass, p1, p2, cd, w):
        ok = (b >= 0) & (mass >= float(ed[0])) & (mass < float(ed[-1]))
        if not IS_Z:                                   # onia steps (Upsilon and charmonium)
            ok = ok & (torch.minimum(p1, p2) >= HM.STEPS[0]) & (torch.maximum(p1, p2) >= HM.STEPS[1])
        ptp = torch.sqrt(torch.clamp(p1 * p1 + p2 * p2 + 2.0 * p1 * p2 * cd, min=0.0))
        ipt = torch.clamp(torch.searchsorted(pte, ptp.contiguous(), right=True) - 1, 0, H.NPT - 1)
        im = torch.clamp(torch.searchsorted(edt, mass.contiguous(), right=True) - 1, 0, nf - 1)
        flat = ((b * H.NPT + ipt) * nf + im)[ok]
        ww = w[ok]
        h[0].view(-1).index_add_(0, flat, ww)
        h[1].view(-1).index_add_(0, flat, ww * ww)

    ka, sums = {}, {"w": 0.0, "pairs": 0}
    try:
        for bi, (pool, wv, seedl) in enumerate(HM.blocks()):
            sums["w"] += float(np.sum(wv))
            sums["pairs"] += int(pool["n"])
            Pd = GG.pool_to_device(pool)
            wall = T(wv)
            idx, sl = np.arange(int(pool["n"]), dtype=np.int64), [int(s) for s in seedl]
            infos = []
            kern.cmap.zero_()
            m = GG.make_model(RES, Pd, idx, sl, n_rep=1, weights=None)
            off = 0
            with torch.no_grad():
                for ci, ch in enumerate(m["chunks"]):
                    n = int(ch["n"])
                    w = wall[off:off + n]
                    pre = NI.prep(ch, GG.group4(ch["eta"]), maps)
                    info = pass_info(pre, T, pmap, charm)
                    infos.append(info)
                    pp, pn, cosd, good = NI.kin(pre, x_net, "all")
                    mass = NI.mass(pre, pp, pn, cosd, f.M_MU)
                    b = NM.rows_of(pre, pp, pn, good)
                    if IS_CHARM:
                        fill(hist["N"], b, mass, pp, pn, cosd, w * pass_weight(info, b, tab, K0))
                        fill(hist["N_alt"], b, mass, pp, pn, cosd, w * pass_weight(info, b, tab, K1))
                        fill(hist["N_nopass"], b, mass, pp, pn, cosd, w)
                    else:
                        fill(hist["Nnp"], b, mass, pp, pn, cosd, w)
                        fill(hist["N"], b, mass, pp, pn, cosd, w * pass_weight(info, b, tab) if PASS_ON else w)
                    if bi == 0 and ci == 0:
                        ka["KN0"] = NM.kn0(ch, pre, par["V0"], f)
                    off += n
            GG.free(m)
            kern.cmap.copy_(saved)
            m = GG.make_model(RES, Pd, idx, sl, n_rep=1, weights=None)
            off = 0
            with torch.no_grad():
                for ci, ch in enumerate(m["chunks"]):
                    n = int(ch["n"])
                    w = wall[off:off + n]
                    for vid in ("V0", "V1"):
                        b, mass, p1, p2, cd = HM.entries(ch, par[vid])
                        fill(hist[vid], b, mass, p1, p2, cd, w)
                        if vid == "V1":
                            fill(hist["V1p"], b, mass, p1, p2, cd, w * (pass_weight(infos[ci], b, tab, K0) if IS_CHARM else pass_weight(infos[ci], b, tab)) if PASS_ON else w)
                    off += n
            GG.free(m)
            del Pd, wall, infos
            torch.cuda.empty_cache()
            HM.tl("block %d, %d pairs, %.0f s" % (bi, pool["n"], time.time() - t0))
    finally:
        kern.cmap.copy_(saved)
    os.makedirs(CACHE, exist_ok=True)
    hn = {v: hist[v].cpu().numpy() for v in names}
    np.savez_compressed(os.path.join(CACHE, "gi_%s%s.npz" % (LINE, SUFFIX)), cells=np.array(cells), edges=ed, ptedges=H.PTE, variants=np.array(names), **hn)
    old = os.path.join(H.CACHE, "ho_%s%s.npz" % (LINE, "_smoke" if SMOKE else ""))
    if os.path.exists(old):
        z0 = np.load(old)
        rel = {v: [float(np.abs(hn[v][k] - z0[v][k]).max() / z0[v][k].max()) for k in (0, 1)] for v in ("V0", "V1")}
        ka["KN1"] = {"largest_relative_difference_w_and_w2": rel, "file": old, "pass": bool(max(max(r) for r in rel.values()) < 1e-6)}
    oldn = os.path.join(NM.CACHE, "ni_%s%s.npz" % (LINE, "_smoke" if SMOKE else ""))
    if os.path.exists(oldn) and FIELDS == DEF_FIELDS and KEY == "wide_n2p0":
        z0 = np.load(oldn)
        # charmonium: the rebuilt N (with its 12-04 pass weight) against the cached N; Z / Upsilon: Nnp (unweighted) against the cached N
        rel = [float(np.abs(hn["N" if IS_CHARM else "Nnp"][k] - z0["N"][k]).max() / z0["N"][k].max()) for k in (0, 1)]
        if IS_CHARM:
            rel += [float(np.abs(hn[v][k] - z0[v][k]).max() / z0[v][k].max()) for v in ("N_alt", "N_nopass", "V1p") for k in (0, 1)]
        ka["KG1"] = {"largest_relative_difference_w_and_w2": rel, "file": oldn, "pass": bool(max(rel) < 1e-6)}
    else:
        ka["KG1"] = {"note": "not applicable (non-default fields or no 12-04 cache)"}
    if not PASS_ON and not IS_CHARM:
        ka["KG2"] = {"V1p_equals_V1": bool(np.array_equal(hn["V1p"], hn["V1"])), "N_equals_Nnp": bool(np.array_equal(hn["N"], hn["Nnp"]))}
    out = {"label": "probe; exploratory; templates with the pass weight of the rule 'both muons have a global track'", "line": LINE, "mode": MODE,
           "cells": list(cells), "variants": names, "fields_file": FIELDS, "fields_key": KEY, "pass_weight_on": PASS_ON,
           "pass_weight_kind": "12-04 charmonium treatment (ds_pass map / ni_pass_table.json), untouched by the switches" if IS_CHARM else "pair map at generated kinematics" if IS_Z else "Upsilon1S observed numbers by row and sign of D (generated)",
           "known_answers": ka, "pairs": sums["pairs"], "weight_sum": sums["w"], "wall_s": time.time() - t0,
           "totals": {v: float(hn[v][0].sum()) for v in names}}
    json.dump(out, open(os.path.join(HERE, "gi_model_%s%s.json" % (LINE, SUFFIX)), "w", encoding="utf-8"), indent=1)
    HM.tl(json.dumps({k: out[k] for k in ("known_answers", "totals", "wall_s")}))


if __name__ == "__main__":
    main()
