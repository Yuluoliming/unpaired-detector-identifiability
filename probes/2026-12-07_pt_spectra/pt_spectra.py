# -*- coding: utf-8 -*-
"""Truth-level and output-level pT of the pairs that make the model templates (probe; display only; nothing enters a fit).

Label: probe; my implementation (Fable), no second implementation.
Ziqing 2026-12-07 (for a reply to Virat Varada and Jessica Howard): can the pT of the truth sample ("prior" in his
usage) and the pT of the model's output (kernel + fitted correction / fine-grid fields) be drawn for the four regions
(J/psi, psi(2S), Upsilon(1S), Z), and how is the relation between the two expressed.

Asks: for the pairs that make the templates of the interpolation of 2026-12-04, how different are the single-muon pT
and the pair pT before the response (generated: after radiation, before the detector) and after it, set next to how
different the pair mass is.
Does: one line per call (env NI_LINE = Jpsi | psi2S | Y1S | Z ; NI_MODE = smoke | real), the same blocks, pair weights
and kernel draws as probes/2026-12-04_network_interpolation/ni_model.py.  Three outputs of the same truth pairs:
  K   the kernel as it is (its simulated phi map on), no correction                       (ni_model variant V0)
  T   the kernel as it is + the twelve parameters of the fit of 2026-12-03 (kbase3)        (V1; V1p for charmonium)
  F   the bare kernel + the fields of step two (window 2 sigma68, scale's own prior) + the direction term   (N)
The response is the relative curvature residual r':  pT_out = pT_gen / (1 + r')   (ni_core.kin, ho_model.entries).
Selection, on OUTPUT quantities, exactly that of the templates plus the display window on the reconstructed mass:
a cell row from the corrected pT (rows_of / entries), for the onia the steps softer >= 8 and harder >= 13 GeV on the
corrected pT, reconstructed mass inside the line's window (J/psi 2.95-3.25, psi(2S) 3.5661-3.8061, Upsilon(1S)
9.2103-9.7103, Z 81-101: the windows of ni_truth.py).  Weights: the pair weight of the pool; times the pass weight for
T and F of the charmonium (the model's side of the rule "moved to the decay point, drop what cannot move"), as in the
stored templates.  For every selected pair the GENERATED and the OUTPUT values are histogrammed with the same weight:
  mu_gen / mu_out      pT of each of the two muons, 0-200 GeV in 0.25 GeV bins
  pair_gen / pair_out  pT of the pair, 0-200 GeV in 0.25 GeV bins
  mass_gen / mass_out  mass of the pair, 600 bins across the window
  resp_mu              ln(pT_out / pT_gen) of each muon, by generated pT (8 bins) and |eta_gen| below / above 1.2
  resp_pair, resp_mass ln(out / gen) of the pair pT and of the mass
Every histogram has an underflow bin first and an overflow bin last.  Histograms are kept per block of the pool, so
that the spread between blocks shows the noise.  Counts of pairs crossing the steps (onia):
  in   share of the selected weight whose GENERATED pT fail the steps
  out  among pairs with a row, in the window and with generated pT above the steps: share that fail on the output pT

Known answers (written before the first run, 2026-12-07):
  KP0  the fine templates (mass x reconstructed pair pT x row) refilled here for K, T, F equal those stored on
       2026-12-04 (ni_<line>.npz: V0, V1 or V1p, N): largest |difference| below 1e-9 of the largest bin, for the sums
       of w and of w^2.  This shows the pT histograms are made of the templates' pairs, weights and selection.
  KP1  every pT, mass and response histogram, with its two end bins, sums to the selected weight (twice for the
       single-muon ones) to 1e-9 relative; the overflow of the pT histograms holds less than 1e-4 of the weight.
  KP2  the half width of the central 68.27 percent of the output mass in the window, from the 600 bins, equals the
       one stored in ni_truth_widths.json (kernel alone, + twelve parameters, + fields) within 2 percent.
Predictions (written before the first run, 2026-12-07; probability).  Bins are 1 GeV wide; "holds 1 percent" = at
least 1 percent of the selected weight (of the 2 x weight for single muons) in the truth histogram.
  PP1 (0.80)  onia, F: output / truth of the single-muon pT is within 3 percent of 1 in every bin that holds 1 percent
              and starts at 15 GeV or above (2 GeV above the upper step).
  PP2 (0.80)  Z, F: the same ratio is within 10 percent of 1 in every bin that holds 1 percent, and more than
              2 percent from 1 in at least one bin between 40 and 55 GeV (the Jacobian edge).
  PP3 (0.80)  half width of the central 68.27 percent of ln(pT_out / pT_gen), all selected muons, F: between
              1.2 and 3.0 percent for each of the four lines.
  PP4 (0.75)  |median of ln(pT_out / pT_gen)| below 2e-3 for each line, F.
  PP5 (0.70)  pair pT, F: for the onia output / truth within 3 percent of 1 in every bin that holds 1 percent and
              starts at 24 GeV or above; for the Z more than 2 percent from 1 in at least one bin below 10 GeV.
  PP6 (0.70)  J/psi, F: the "in" share is between 0.5 and 4 percent.
  PP7 (0.80)  K, T and F agree: their single-muon ratios differ by less than 1 percent in every bin counted in PP1
              (onia) and PP2 (Z).
(The predictions are judged in plot_pt.py, which fixes the 1 GeV bins.)
Added after the first real run (2026-12-07), nothing above changed: KP2 failed for Upsilon(1S) (half width 5 to 7 percent
above the stored one).  Cause: the Upsilon pools have unit weights (a gun with a pT^-4 spectrum) and the interpolation
reweights each cell's template in bins of the reconstructed pair pT to the data (ho_fit.build; stored in
ni_fit_results.json -> configurations -> "Ups|weighted" -> fw for the fields, "Ups|weighted, reference V1" for the two
map-on variants).  Without those weights the spectrum drawn would be the gun's, not the one the interpolation used.
They are now applied to the Upsilon histograms (not to the fine templates of KP0, which are stored without them).
The first run is kept as pt_Y1S_first_run_unit_weights.*.
usage: NI_LINE=Jpsi NI_MODE=real python -B pt_spectra.py   -> pt_<line>.npz, pt_<line>.json next to this script
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-04_network_interpolation"))
import ni_truth as NT  # noqa: E402  (imports ni_model, which reads NI_LINE and NI_MODE; nothing runs on import)

NM = NT.NM
HM, NI, GG, torch, H = NM.HM, NM.NI, NM.GG, NM.torch, NM.H
LINE, MODE, TAG, RES, REG, CHARM = NM.LINE, NM.MODE, NM.TAG, NM.RES, NM.REG, NM.CHARM
F64 = torch.float64
WINDOW = NT.WINDOW
VAR = ("K", "T", "F")
STORED = {"K": "V0", "T": "V1p" if CHARM else "V1", "F": "N"}
MU = (0.0, 200.0, 800)
PR = (0.0, 200.0, 800)
NMASS = 600
RS = {"mu": (-0.25, 0.25, 2000), "pair": (-1.0, 1.0, 2000), "mass": (-0.25, 0.25, 2000)}
PTB = np.array([0.0, 8.0, 10.0, 13.0, 20.0, 30.0, 50.0, 80.0, 1e9])
ETA_SPLIT = 1.2
KEYS = ("mu_gen", "mu_out", "pair_gen", "pair_out", "mass_gen", "mass_out", "resp_mu", "resp_pair", "resp_mass", "sums")
Q68 = (0.158655, 0.5, 0.841345)
WIDTH_KEY = {"Jpsi": "Jpsi", "psi2S": "psi2S", "Y1S": "Ups", "Z": "Z"}
WIDTH_FIELD = {"K": "output_kernel_alone", "T": "output_kernel_twelve_parameters", "F": "output_kernel_fields"}


def quant(h, lo, hi, qs=Q68):
    """Quantiles of a histogram whose first and last entries are the underflow and the overflow."""
    nb = h.size - 2
    c = np.cumsum(h) / h.sum()
    upper = lo + (hi - lo) * np.arange(nb + 1) / nb          # upper edges of entries 0 .. nb
    return [float(np.interp(q, c[:-1], upper)) for q in qs]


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
    ptb = torch.as_tensor(PTB, dtype=F64, device=dev)
    nptb = PTB.size - 1
    kern = GG.S["kernel"]
    saved = kern.cmap.clone()
    maps = NI.load_map(NM.MAP_JSON)
    x = T(np.load(NM.fields_file())["wide_n2p0"])
    par = {"K": GG.G.par4(np.zeros(12)), "T": GG.G.par4(HM.THETA1)}
    is_onia = RES == "J"
    S0, S1 = HM.STEPS
    mm = f.M_MU * f.M_MU
    fine = {v: torch.zeros(2, nrow, H.NPT, nf, dtype=F64, device=dev) for v in VAR}
    if CHARM:
        import ds_pass as P
        pnet, psc = P.load_net(os.path.join(NM.DS, "ds_pass_net.pt"))
        tb = json.load(open(os.path.join(NT.HERE, "ni_pass_table.json"), encoding="utf-8"))
        rr = tb["resonances"][LINE]
        tab = torch.ones(2, nrow + 1, dtype=F64, device=dev)                 # the last column serves b = -1
        for k, c in enumerate(tb["cells"]):
            if c in cells:
                tab[0, cells.index(c)], tab[1, cells.index(c)] = rr["used_D_negative_by_cell"][k], rr["used_D_positive_by_cell"][k]

    def pw(b, info):
        return info["eps"] if NM.PASS_KINDS[0] == "map" else tab[info["dpos"], b]

    ups = None
    if REG == "Ups":
        cfg = json.load(open(os.path.join(NT.HERE, "ni_fit_results.json"), encoding="utf-8"))["configurations"]
        ups = {}
        for v, key in (("F", "Ups|weighted"), ("K", "Ups|weighted, reference V1"), ("T", "Ups|weighted, reference V1")):
            t = torch.zeros(nrow + 1, H.NPT, dtype=F64, device=dev)          # the last row serves b = -1; cells outside the fit: 0
            for c, by_line in cfg[key]["fw"].items():
                if int(c) in cells:
                    t[cells.index(int(c))] = T(np.array(by_line[LINE], dtype=float))
            ups[v] = t

    def ptw(v, b, p1, p2, cd):
        """Upsilon lines: the pair-pT weight of the interpolation (cell x reconstructed pair-pT bin); 1 for the other lines."""
        if ups is None:
            return 1.0
        ptp = torch.sqrt(torch.clamp(p1 * p1 + p2 * p2 + 2.0 * p1 * p2 * cd.to(F64), min=0.0))
        ipt = torch.clamp(torch.searchsorted(pte, ptp.contiguous(), right=True) - 1, 0, H.NPT - 1)
        return ups[v][b, ipt]

    def new_hists():
        z = lambda *s: torch.zeros(*s, dtype=F64, device=dev)
        return {"mu_gen": z(MU[2] + 2), "mu_out": z(MU[2] + 2), "pair_gen": z(PR[2] + 2), "pair_out": z(PR[2] + 2), "mass_gen": z(NMASS + 2),
                "mass_out": z(NMASS + 2), "resp_mu": z(nptb, 2, RS["mu"][2] + 2), "resp_pair": z(RS["pair"][2] + 2), "resp_mass": z(RS["mass"][2] + 2),
                "sums": z(6)}

    def index(v, lo, hi, nb):
        return torch.clamp(torch.floor((v - lo) * (nb / (hi - lo))).to(torch.int64) + 1, 0, nb + 1)

    def hfill(h, v, rng, w):
        h.index_add_(0, index(v, rng[0], rng[1], h.numel() - 2), w)

    def fill_fine(h, b, mass, p1, p2, cd, w):
        """ni_model.fill, word for word."""
        ok = (b >= 0) & (mass >= float(ed[0])) & (mass < float(ed[-1]))
        if is_onia:
            ok = ok & (torch.minimum(p1, p2) >= S0) & (torch.maximum(p1, p2) >= S1)
        ptp = torch.sqrt(torch.clamp(p1 * p1 + p2 * p2 + 2.0 * p1 * p2 * cd, min=0.0))
        ipt = torch.clamp(torch.searchsorted(pte, ptp.contiguous(), right=True) - 1, 0, H.NPT - 1)
        im = torch.clamp(torch.searchsorted(edt, mass.contiguous(), right=True) - 1, 0, nf - 1)
        flat = ((b * H.NPT + ipt) * nf + im)[ok]
        ww = w[ok]
        h[0].view(-1).index_add_(0, flat, ww)
        h[1].view(-1).index_add_(0, flat, ww * ww)

    def gen_chunk(ch):
        """Generated pT and eta of the two muons in chunk order, cos of their generated opening angle in phi, generated mass."""
        n = int(ch["n"])
        g, e, p = ch["gpt"].to(F64), ch["eta"].to(F64), ch["phi"].to(F64)
        g1, g2, e1, e2 = g[:n], g[n:], e[:n], e[n:]
        cdg = torch.cos(p[:n] - p[n:])
        en1 = torch.sqrt(g1 * g1 * torch.cosh(e1) ** 2 + mm)
        en2 = torch.sqrt(g2 * g2 * torch.cosh(e2) ** 2 + mm)
        mg = torch.sqrt(torch.clamp(2.0 * mm + 2.0 * (en1 * en2 - g1 * g2 * (cdg + torch.sinh(e1) * torch.sinh(e2))), min=0.0))
        return g1, g2, e1, e2, cdg, mg

    def record(h, gen, p1, p2, cd, mrec, b, w):
        g1, g2, e1, e2, cdg, mg = gen
        yes = torch.ones_like(b, dtype=torch.bool)
        so = ((torch.minimum(p1, p2) >= S0) & (torch.maximum(p1, p2) >= S1)) if is_onia else yes
        sg = ((torch.minimum(g1, g2) >= S0) & (torch.maximum(g1, g2) >= S1)) if is_onia else yes
        cellok = (b >= 0) & (mrec >= WINDOW[0]) & (mrec < WINDOW[1])
        sel = cellok & so
        ws = w[sel]
        G1, G2, P1, P2 = g1[sel], g2[sel], p1[sel], p2[sel]
        qg = torch.sqrt(torch.clamp(G1 * G1 + G2 * G2 + 2.0 * G1 * G2 * cdg[sel], min=0.0))
        qo = torch.sqrt(torch.clamp(P1 * P1 + P2 * P2 + 2.0 * P1 * P2 * cd[sel].to(F64), min=0.0))
        for a, k in ((G1, "mu_gen"), (G2, "mu_gen"), (P1, "mu_out"), (P2, "mu_out")):
            hfill(h[k], a, MU, ws)
        hfill(h["pair_gen"], qg, PR, ws)
        hfill(h["pair_out"], qo, PR, ws)
        hfill(h["mass_gen"], mg[sel], WINDOW, ws)
        hfill(h["mass_out"], mrec[sel], WINDOW, ws)
        nb = RS["mu"][2]
        for G, Pq, E in ((G1, P1, e1[sel]), (G2, P2, e2[sel])):
            ipt = torch.clamp(torch.searchsorted(ptb, G.contiguous(), right=True) - 1, 0, nptb - 1)
            ie = (E.abs() >= ETA_SPLIT).to(torch.int64)
            h["resp_mu"].view(-1).index_add_(0, (ipt * 2 + ie) * (nb + 2) + index(torch.log(Pq / G), RS["mu"][0], RS["mu"][1], nb), ws)
        tiny = 1e-9
        hfill(h["resp_pair"], torch.log(torch.clamp(qo, min=tiny) / torch.clamp(qg, min=tiny)), RS["pair"], ws)
        hfill(h["resp_mass"], torch.log(torch.clamp(mrec[sel], min=tiny) / torch.clamp(mg[sel], min=tiny)), RS["mass"], ws)
        s = h["sums"]
        s[0] += ws.sum()
        s[1] += w[sel & ~sg].sum()
        s[2] += w[cellok & sg].sum()
        s[3] += w[cellok & sg & ~so].sum()
        s[4] += (ws * ws).sum()
        s[5] += sel.sum()

    per_block, sums = [], {"w": 0.0, "pairs": 0}
    try:
        for bi, (pool, wv, seedl) in enumerate(HM.blocks()):
            sums["w"] += float(np.sum(wv))
            sums["pairs"] += int(pool["n"])
            Pd = GG.pool_to_device(pool)
            wall = T(wv)
            idx, sl = np.arange(int(pool["n"]), dtype=np.int64), [int(s) for s in seedl]
            hb = {v: new_hists() for v in VAR}
            infos = []
            # ---- pass 1: the kernel's map off, the fields (F)
            kern.cmap.zero_()
            m = GG.make_model(RES, Pd, idx, sl, n_rep=1, weights=None)
            off = 0
            with torch.no_grad():
                for ch in m["chunks"]:
                    n, pos1 = int(ch["n"]), ch["pos1"]
                    w = wall[off:off + n]
                    pre = NI.prep(ch, GG.group4(ch["eta"]), maps)
                    info = {}
                    if CHARM:
                        info["dpos"] = torch.as_tensor((pre["d_gen"] >= 0).astype(np.int64), device=dev)
                        if NM.PASS_KINDS[0] == "map":
                            g = lambda k: pre[k].cpu().numpy()
                            info["eps"] = T(P.predict(pnet, P.features(pre["d_gen"], g("gpt_p"), g("gpt_n"), g("eg_p"), g("eg_n"), psc)))
                    infos.append(info)
                    pp, pn, cosd, good = NI.kin(pre, x, "all")
                    mrec = NI.mass(pre, pp, pn, cosd, f.M_MU)
                    b = NM.rows_of(pre, pp, pn, good)
                    wF = w * pw(b, info) if CHARM else w
                    fill_fine(fine["F"], b, mrec, pp, pn, cosd, wF)
                    record(hb["F"], gen_chunk(ch), torch.where(pos1, pp, pn), torch.where(pos1, pn, pp), cosd, mrec, b, wF * ptw("F", b, pp, pn, cosd))
                    off += n
            GG.free(m)
            # ---- pass 2: the kernel's map on, the same draws (K, T)
            kern.cmap.copy_(saved)
            m = GG.make_model(RES, Pd, idx, sl, n_rep=1, weights=None)
            off = 0
            with torch.no_grad():
                for ci, ch in enumerate(m["chunks"]):
                    n = int(ch["n"])
                    w = wall[off:off + n]
                    gen = gen_chunk(ch)
                    for v in ("K", "T"):
                        b, mrec, p1, p2, cd = HM.entries(ch, par[v])
                        wv2 = w * pw(b, infos[ci]) if (CHARM and v == "T") else w
                        fill_fine(fine[v], b, mrec, p1, p2, cd, wv2)
                        record(hb[v], gen, p1, p2, cd, mrec, b, wv2 * ptw(v, b, p1, p2, cd))
                    off += n
            GG.free(m)
            per_block.append({v: {k: hb[v][k].cpu().numpy() for k in KEYS} for v in VAR})
            del Pd, wall, infos, hb
            torch.cuda.empty_cache()
            HM.tl("block %d, %d pairs, %.0f s" % (bi, pool["n"], time.time() - t0))
    finally:
        kern.cmap.copy_(saved)

    arr = {"%s_%s" % (v, k): np.stack([pb[v][k] for pb in per_block]) for v in VAR for k in KEYS}
    np.savez_compressed(os.path.join(HERE, "pt_%s%s.npz" % (LINE, TAG)), mu_range=np.array(MU, float), pair_range=np.array(PR, float),
                        mass_range=np.array([WINDOW[0], WINDOW[1], NMASS], float), resp_mu_range=np.array(RS["mu"], float),
                        resp_pair_range=np.array(RS["pair"], float), resp_mass_range=np.array(RS["mass"], float), resp_pt_edges=PTB,
                        eta_split=np.array(ETA_SPLIT), steps=np.array(HM.STEPS if is_onia else (0.0, 0.0)), **arr)

    # ---- known answers and readings
    ka = {}
    stored = os.path.join(NM.CACHE, "ni_%s%s.npz" % (LINE, TAG))
    if os.path.exists(stored):
        z0 = np.load(stored)
        rel = {}
        for v in VAR:
            mine = fine[v].cpu().numpy()
            rel[v] = [float(np.abs(mine[k] - z0[STORED[v]][k]).max() / z0[STORED[v]][k].max()) for k in (0, 1)]
        ka["KP0"] = {"stored_variants": STORED, "largest_relative_difference_w_and_w2": rel, "file": stored,
                     "pass": bool(max(max(r) for r in rel.values()) < 1e-9)}
    else:
        ka["KP0"] = {"pass": None, "note": "no stored template " + stored}
    tot = {v: {k: arr["%s_%s" % (v, k)].sum(axis=0) for k in KEYS} for v in VAR}
    worst, over = 0.0, 0.0
    for v in VAR:
        s0 = tot[v]["sums"][0]
        for k in KEYS[:-1]:
            mult = 2.0 if k in ("mu_gen", "mu_out", "resp_mu") else 1.0
            worst = max(worst, abs(tot[v][k].sum() / (mult * s0) - 1.0))
        for k in ("mu_gen", "mu_out", "pair_gen", "pair_out"):
            over = max(over, float(tot[v][k][-1] / tot[v][k].sum()))
    ka["KP1"] = {"largest_relative_difference_of_a_histogram_sum": float(worst), "largest_overflow_share_of_a_pT_histogram": over,
                 "pass": bool(worst < 1e-9 and over < 1e-4)}
    wfile = os.path.join(NT.HERE, "ni_truth_widths.json")
    read = {}
    wst = json.load(open(wfile, encoding="utf-8"))["widths_GeV"].get(WIDTH_KEY.get(LINE, ""), {}) if (os.path.exists(wfile) and not TAG) else {}
    kp2 = {}
    for v in VAR:
        t = tot[v]
        s = t["sums"]
        qm = quant(t["mass_out"], WINDOW[0], WINDOW[1])
        hw = 0.5 * (qm[2] - qm[0])
        if WIDTH_FIELD[v] in wst:
            kp2[v] = {"here_GeV": hw, "stored_GeV": wst[WIDTH_FIELD[v]], "ratio": hw / wst[WIDTH_FIELD[v]]}
        rm_all = t["resp_mu"].sum(axis=(0, 1))
        by = {}
        for ie, name in ((0, "abs_eta_below_1.2"), (1, "abs_eta_1.2_and_above")):
            by[name] = [{"gen_pt_from_GeV": float(PTB[i]), "weight_share": float(t["resp_mu"][i, ie].sum() / rm_all.sum()),
                         "q16_q50_q84": quant(t["resp_mu"][i, ie], RS["mu"][0], RS["mu"][1]) if t["resp_mu"][i, ie].sum() > 0 else None}
                        for i in range(nptb)]
        read[v] = {"selected_weight": float(s[0]), "selected_pairs": int(round(s[5])), "effective_pairs": float(s[0] ** 2 / s[4]) if s[4] > 0 else 0.0,
                   "share_in_generated_pt_fail_the_steps": float(s[1] / s[0]) if is_onia else None,
                   "share_out_generated_pass_output_fails": float(s[3] / s[2]) if is_onia else None,
                   "ln_pt_out_over_gen_single_muon_q16_q50_q84": quant(rm_all, RS["mu"][0], RS["mu"][1]),
                   "ln_pair_pt_out_over_gen_q16_q50_q84": quant(t["resp_pair"], RS["pair"][0], RS["pair"][1]),
                   "ln_mass_out_over_gen_q16_q50_q84": quant(t["resp_mass"], RS["mass"][0], RS["mass"][1]),
                   "mass_out_half_width_68_GeV": hw, "single_muon_response_by_gen_pt_and_eta": by}
    if kp2:
        ka["KP2"] = {"by_variant": kp2, "pass": bool(all(abs(r["ratio"] - 1.0) < 0.02 for r in kp2.values()))}
    else:
        ka["KP2"] = {"pass": None, "note": "not judged (smoke mode or no stored width)"}
    out = {"label": "probe; truth-level and output-level pT of the templates' pairs; display only; sandbox numbers", "line": LINE, "mode": MODE,
           "cells": list(cells), "window_GeV": list(WINDOW), "steps_GeV": list(HM.STEPS) if is_onia else None, "variants": {"K": "kernel as it is",
           "T": "kernel + twelve parameters (kbase3)", "F": "bare kernel + fields (wide_n2p0) + direction term"}, "pass_weight": NM.PASS_KINDS[0] if CHARM else None,
           "upsilon_pair_pt_weights": {"F": "Ups|weighted", "K": "Ups|weighted, reference V1", "T": "Ups|weighted, reference V1"} if ups is not None else None,
           "blocks": len(per_block), "pairs": sums["pairs"], "weight_sum": sums["w"], "known_answers": ka, "readings": read, "wall_s": time.time() - t0}
    json.dump(out, open(os.path.join(HERE, "pt_%s%s.json" % (LINE, TAG)), "w", encoding="utf-8"), indent=1)
    brief = {v: {k: read[v][k] for k in ("selected_weight", "share_in_generated_pt_fail_the_steps", "share_out_generated_pass_output_fails",
                                         "ln_pt_out_over_gen_single_muon_q16_q50_q84", "mass_out_half_width_68_GeV")} for v in VAR}
    HM.tl(json.dumps({"known_answers": ka, "brief": brief, "wall_s": out["wall_s"]}))


if __name__ == "__main__":
    main()
