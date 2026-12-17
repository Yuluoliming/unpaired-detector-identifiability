# -*- coding: utf-8 -*-
"""Model templates of the interpolation with the network alone (probe; sandbox seeds; numbers are not results).

Label: probe; my implementation (Fable), no second implementation.
Ziqing 2026-12-04: "先做网络的内推".  The fields of step two of the network route (trained on J/psi and Z rows; the
scale's own prior, probes/2026-12-04_scale_prior/sp_fields.npz) are put on truth-level pairs of each resonance line,
with NO twelve-parameter layer:
    r' = c + (1 + K)(r - c) + E + q (pT / 45) O - L / pT       on the bare kernel (simulated phi map off)
    stored direction: "the direction follows the momentum error", lever arm fixed (ni_core.py)
and histogrammed as ho_model.py did on 2026-12-03 (cell from the corrected pT; steps 8 / 13 GeV on the corrected pT
of the onia; reconstructed pair pT x fine mass).
One line per call: env NI_LINE = Jpsi | psi2S | Y1S | Y2S | Y3S | Z ; NI_MODE = smoke | real.
Pools, weights, blocks and kernel seeds are those of ho_model.blocks(): the same draws as on 2026-12-03, on purpose,
so that the two map-on variants must come out as they were stored (KN1).
Variants
  map on  (the kernel as it is)   V0     theta = 0                      } exactly the variants of 2026-12-03
                                  V1     theta = kbase3                 }
                                  V1p    V1 times the pass weight (charmonium only)
  map off (the network route)     B      no field, no direction term (the bare kernel)
                                  N      fields "wide_n2p0", term "all", split on           <- the main model
                                  N15, N25, Nfz   fields of the windows 1.5 sigma68, 2.5 sigma68, frozen
                                  Noff   fields "wide_off_n2p0" (fitted without the term), term off
                                  Nold   fields "old_n2p0" (the old prior of the scale), term "all"
                                  N_alt, N_nopass   N with the other pass weight, with none (charmonium only)
Pass weight (the model's side of the rule "phi moved to the decay point, pairs that cannot be moved dropped")
  J/psi    main: the map ds_pass_net.pt at the generated kinematics (as in step two); other: the table of
           ni_pass_table.json by reconstructed cell and sign of D = phi(mu-) - phi(mu+)
  psi(2S)  main: its own table (the J/psi map does not carry over to another resonance: 2026-12-04, 0.850 predicted
           against 0.874 observed); other: the J/psi map
  Upsilon lines, Z: none (their data are not moved and nothing is dropped)
Output: D:/otus_program_data/probe_cache/network_interpolation_2026-12-04/ni_<line>.npz (format of ho_model.py),
ni_model_<line>.json next to this script, and for J/psi and Z ni_ka_<line>.npz: pairs of the first chunk in the
format of nj_extract.py with my masses, for ni_ka.py.

Known answers (written before the first run, 2026-12-04):
  KN0  first chunk, ni_core.kin(no field, term off) against ho_model.entries(theta = 0): rows identical, masses
       equal to 1e-10 GeV, corrected pT to 1e-10 (relative).
  KN1  the histograms of V0 and V1 equal those stored on 2026-12-03 (ho_<line>.npz): largest |difference| below 1e-6
       of the largest bin, for the sums of w and of w^2.
  KN2  (ni_ka.py) the masses of ni_core equal those of nt_model.ChainT on the same pairs to 1e-10 GeV.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
LINE = os.environ.get("NI_LINE", "Jpsi")
MODE = os.environ.get("NI_MODE", "smoke")
os.environ["HO_LINE"], os.environ["HO_MODE"] = LINE, MODE
for _k in ("HO_CENTRED", "HO_FIELD_EXTRA", "HO_MSCALE", "HO_SEED", "HO_NHI", "HO_NLO"):
    os.environ.pop(_k, None)
DS = os.path.join(PROBES, "2026-12-03_decay_point_selection")
for _p in (DS, os.path.join(PROBES, "2026-12-03_heldout_interpolation"), HERE):
    sys.path.insert(0, _p)
import ho_model as HM  # noqa: E402
import ni_core as NI  # noqa: E402

H, GG, torch = HM.H, HM.GG, HM.torch
SMOKE, RES, REG = HM.SMOKE, HM.RES, HM.REG
TAG = "_smoke" if SMOKE else ""
CACHE = "D:/otus_program_data/probe_cache/network_interpolation_2026-12-04"
SP = os.path.join(PROBES, "2026-12-04_scale_prior")
MAP_JSON = os.path.join(PROBES, "2026-12-04_network_step2_direction_term", "lever_arm_map.json")
NETDEF = (("N", "wide_n2p0", "all"), ("N15", "wide_n1p5", "all"), ("N25", "wide_n2p5", "all"), ("Nfz", "wide_frozen", "all"),
          ("Noff", "wide_off_n2p0", "off"), ("Nold", "old_n2p0", "all"))
CHARM = LINE in ("Jpsi", "psi2S")
PASS_KINDS = {"Jpsi": ("map", "table"), "psi2S": ("table", "map")}.get(LINE)
F64 = torch.float64
N_DUMP = 200_000


def fields_file():
    real = os.path.join(SP, "sp_fields.npz")
    return real if (os.path.exists(real) or not SMOKE) else os.path.join(SP, "sp_fields_smoke.npz")


def rows_of(pre, pp, pn, good):
    """The row (index in the resonance's cell list) from the corrected pT, as ho_model.entries; -1: not used."""
    S = GG.S
    a_p, a_n = pre["er_p"].abs(), pre["er_n"].abs()
    pbar, abar = 0.5 * (pp + pn), 0.5 * (a_p + a_n)
    ee, pe = S["eta_edges"], S["pt_edges"]
    ieta = torch.searchsorted(ee, abar.contiguous(), right=True) - 1
    ipt = torch.searchsorted(pe, pbar.contiguous(), right=True) - 1
    valid = ((pp > S["pt_min"]) & (pn > S["pt_min"]) & (a_p < S["eta_max"]) & (a_n < S["eta_max"])
             & (abar >= ee[0]) & (abar < ee[-1]) & (pbar >= pe[0]) & (pbar < pe[-1]))
    cell = torch.where(valid, ieta * S["n_pt"] + ipt, torch.full_like(ieta, -1))
    row = S["lut"][RES][cell + 1]
    return torch.where(good & (row >= 0), row, torch.full_like(row, -1))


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
    maps = NI.load_map(MAP_JSON)
    fz = np.load(fields_file())
    net = {"B": (None, "off")}
    for vid, key, mode in NETDEF:
        if key in fz.files:
            net[vid] = (T(fz[key]), mode)
        else:
            HM.tl("fields '%s' not in %s: variant %s left out" % (key, fields_file(), vid))
    par = {"V0": GG.G.par4(np.zeros(12)), "V1": GG.G.par4(HM.THETA1)}
    names = ["V0", "V1"] + (["V1p"] if CHARM else []) + list(net) + (["N_alt", "N_nopass"] if CHARM else [])
    hist = {v: torch.zeros(2, nrow, H.NPT, nf, dtype=F64, device=dev) for v in names}
    is_onia = RES == "J"

    if CHARM:
        import ds_pass as P
        pnet, psc = P.load_net(os.path.join(DS, "ds_pass_net.pt"))
        tb = json.load(open(os.path.join(HERE, "ni_pass_table.json"), encoding="utf-8"))
        rr = tb["resonances"][LINE]
        tab = torch.ones(2, nrow + 1, dtype=F64, device=dev)                 # the last column serves b = -1
        for k, c in enumerate(tb["cells"]):
            if c in cells:
                tab[0, cells.index(c)], tab[1, cells.index(c)] = rr["used_D_negative_by_cell"][k], rr["used_D_positive_by_cell"][k]

    def pw(kind, b, info):
        return info["eps"] if kind == "map" else tab[info["dpos"], b]

    def fill(h, b, mass, p1, p2, cd, w):
        ok = (b >= 0) & (mass >= float(ed[0])) & (mass < float(ed[-1]))
        if is_onia:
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
            # ---- pass 1: map off, the network route
            kern.cmap.zero_()
            m = GG.make_model(RES, Pd, idx, sl, n_rep=1, weights=None)
            off = 0
            with torch.no_grad():
                for ci, ch in enumerate(m["chunks"]):
                    n = int(ch["n"])
                    w = wall[off:off + n]
                    pre = NI.prep(ch, GG.group4(ch["eta"]), maps)
                    info = {}
                    if CHARM:
                        g = lambda k: pre[k].cpu().numpy()
                        info = {"eps": T(P.predict(pnet, P.features(pre["d_gen"], g("gpt_p"), g("gpt_n"), g("eg_p"), g("eg_n"), psc))),
                                "dpos": torch.as_tensor((pre["d_gen"] >= 0).astype(np.int64), device=dev)}
                    infos.append(info)
                    for vid, (x, mode) in net.items():
                        pp, pn, cosd, good = NI.kin(pre, x, mode)
                        mass = NI.mass(pre, pp, pn, cosd, f.M_MU)
                        b = rows_of(pre, pp, pn, good)
                        if not CHARM:
                            fill(hist[vid], b, mass, pp, pn, cosd, w)
                            continue
                        fill(hist[vid], b, mass, pp, pn, cosd, w * pw(PASS_KINDS[0], b, info))
                        if vid == "N":
                            fill(hist["N_alt"], b, mass, pp, pn, cosd, w * pw(PASS_KINDS[1], b, info))
                            fill(hist["N_nopass"], b, mass, pp, pn, cosd, w)
                    if bi == 0 and ci == 0:
                        ka["KN0"] = kn0(ch, pre, par["V0"], f)
                        if LINE in ("Jpsi", "Z") and "N" in net:
                            dump(ch, pre, net["N"][0], f)
                    off += n
            GG.free(m)
            # ---- pass 2: the kernel's map on, the same draws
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
                        if CHARM and vid == "V1":
                            fill(hist["V1p"], b, mass, p1, p2, cd, w * pw(PASS_KINDS[0], b, infos[ci]))
                    off += n
            GG.free(m)
            del Pd, wall, infos
            torch.cuda.empty_cache()
            HM.tl("block %d, %d pairs, %.0f s" % (bi, pool["n"], time.time() - t0))
    finally:
        kern.cmap.copy_(saved)
    os.makedirs(CACHE, exist_ok=True)
    hn = {v: hist[v].cpu().numpy() for v in names}
    np.savez_compressed(os.path.join(CACHE, "ni_%s%s.npz" % (LINE, TAG)), cells=np.array(cells), edges=ed, ptedges=H.PTE, variants=np.array(names), **hn)
    old = os.path.join(H.CACHE, "ho_%s%s.npz" % (LINE, TAG))
    if os.path.exists(old):
        z0 = np.load(old)
        rel = {v: [float(np.abs(hn[v][k] - z0[v][k]).max() / z0[v][k].max()) for k in (0, 1)] for v in ("V0", "V1")}
        ka["KN1"] = {"largest_relative_difference_w_and_w2": rel, "file": old, "pass": bool(max(max(r) for r in rel.values()) < 1e-6)}
    out = {"label": "probe; templates of the interpolation with the network alone", "line": LINE, "mode": MODE, "cells": list(cells), "variants": names,
           "fields_file": fields_file(), "pass_weight": {"main": PASS_KINDS[0], "other": PASS_KINDS[1]} if CHARM else None,
           "known_answers": ka, "pairs": sums["pairs"], "weight_sum": sums["w"], "wall_s": time.time() - t0, "totals": {v: float(hn[v][0].sum()) for v in names}}
    json.dump(out, open(os.path.join(HERE, "ni_model_%s%s.json" % (LINE, TAG)), "w", encoding="utf-8"), indent=1)
    HM.tl(json.dumps({k: out[k] for k in ("known_answers", "totals", "wall_s")}))


def kn0(ch, pre, par0, f):
    n, pos1 = int(ch["n"]), ch["pos1"]
    b0, m0, q1, q2, _ = HM.entries(ch, par0)
    pp, pn, cosd, good = NI.kin(pre, None, "off")
    m1, b1 = NI.mass(pre, pp, pn, cosd, f.M_MU), rows_of(pre, pp, pn, good)
    use = b0 >= 0
    p0p, p0n = torch.where(pos1, q1, q2), torch.where(pos1, q2, q1)
    r = {"pairs": n, "pairs_with_a_row": int(use.sum()), "rows_that_differ": int((b0 != b1).sum()),
         "largest_mass_difference_GeV": float((m1 - m0)[use].abs().max()),
         "largest_relative_pt_difference": float(torch.maximum(((pp - p0p) / p0p)[use].abs().max(), ((pn - p0n) / p0n)[use].abs().max()))}
    r["pass"] = bool(r["rows_that_differ"] == 0 and r["largest_mass_difference_GeV"] < 1e-10 and r["largest_relative_pt_difference"] < 1e-10)
    return r


def dump(ch, pre, x, f):
    """Pairs of one chunk in the format of nj_extract.py, with the masses of ni_core in seven configurations (for ni_ka.py)."""
    conf = {"bare_off": (None, "off", True), "x_off": (x, "off", True), "x_all_split": (x, "all", True), "x_sim_split": (x, "sim", True),
            "x_all_nosplit": (x, "all", False), "bare_all_split": (None, "all", True), "bare_all_nosplit": (None, "all", False)}
    sel = NI.kin(pre, None, "off")[3] & NI.kin(pre, x, "all")[3]
    sel = torch.nonzero(sel)[:N_DUMP, 0]
    c = lambda a: a[sel].cpu().numpy()
    out = {k + "_" + s: c(pre[k + "_" + s]) for k in ("r", "c", "gpt", "ptd", "eg", "pg", "er") for s in "pn"}
    out.update({"grp_p": c(pre["g_p"]).astype(np.float64), "grp_n": c(pre["g_n"]).astype(np.float64), "cdphi": c(ch["cdphi"].to(F64)),
                "w": np.ones(sel.numel()), "row": np.zeros(sel.numel()), "cmap": np.zeros((NI.NEg, NI.NPg)), "x": x.cpu().numpy()})
    for k in ("a", "d", "kappa", "eps"):
        out["par_" + k] = np.zeros(4)
    for name, (xx, mode, split) in conf.items():
        pp, pn, cosd, _ = NI.kin(pre, xx, mode, split)
        out["mine_" + name] = c(NI.mass(pre, pp, pn, cosd, f.M_MU))
    out["m_off"] = out["mine_bare_off"]
    os.makedirs(CACHE, exist_ok=True)
    np.savez(os.path.join(CACHE, "ni_ka_%s%s.npz" % (LINE, TAG)), **out)


if __name__ == "__main__":
    main()
