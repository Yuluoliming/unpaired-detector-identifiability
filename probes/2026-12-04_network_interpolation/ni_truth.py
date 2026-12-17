# -*- coding: utf-8 -*-
"""The truth-level spectrum of the pairs that make the templates (probe; for display; nothing here enters a fit).

Label: probe; my implementation (Fable), no second implementation.
Ziqing 2026-12-04: "以及内推的结果也把Y和Psi2s的真值带上，像这张图里的input" (the figure he points at is
figures/2026-12-03_network_step2_data/input_output_spectra.png, whose "input" is the truth-level sample).

Asks: what goes INTO the model for each line, drawn on the same footing as what comes out of it.
Does: for one line (env NI_LINE, NI_MODE as ni_model.py) the same blocks, pair weights and kernel draws as
ni_model.py; the pairs are those of the main model N (fields "wide_n2p0", direction term "all", split on):
row from the corrected pT, steps 8 / 13 GeV on the corrected pT of the onia, the pass weight for the charmonium.
For those pairs three histograms:
  T      the GENERATED mass of the pair (generator level, after radiation, before any detector), on the fine mass
         grid of the templates and by reconstructed pair-pT bin, exactly like a template (sum w, sum w^2)
  micro  the generated mass on a grid of 0.02 MeV (Z: 1 MeV) inside the line's width window, for the half widths
  N      the reconstructed mass of N, filled again here (known answer KT0)
The generated mass is built from the chunk's generated pT, eta and phi of the two muons with the muon mass, the
same formula as the reconstructed mass (ni_core.mass) with the generated quantities in place of the reconstructed.
Width windows (display only; each is a window the project already used, not a new choice):
  J/psi 2.95-3.25 (the frozen window) ; psi(2S) 3.5661-3.8061 (the table of 2026-11-29) ;
  Upsilon(1S) 9.2103-9.7103 (the table of 2026-11-29) ; Upsilon(2S), (3S): pole +- 0.25 (only the median is read) ;
  Z 81-101 (the frozen window).

Known answers (written before the first run, 2026-12-04):
  KT0  N filled here equals the template stored by ni_model.py (ni_<line>.npz, variant N): largest |difference|
       below 1e-9 of the largest bin, for the sums of w and of w^2.  This shows the truth histogram is made of the
       template's pairs with the template's weights.
  KT1  weighted median of the generated mass inside the width window: within 1 MeV of the pole for the gun lines
       (J/psi, psi(2S), Upsilon lines); within 50 MeV for the Z (a lineshape; the line of KA1 of 2026-12-03).
  KT2  first chunk: the generated mass from the chunk (after its random rotation, eta reflection and charge swap,
       float32 angles) equals the generated mass computed in float64 numpy from the pool's own arrays for the same
       pairs: largest |difference| below 2e-5 GeV (one micro bin).
Predictions (written before the first run, 2026-12-04; probability).  "Inside the window" = the width window.
  PT1 (0.8)  psi(2S): more than 85 percent of the truth's weight inside the window lies within 3 MeV of the pole.
  PT2 (0.8)  Upsilon(1S): between 80 and 92 percent.
  PT3 (0.7)  the half width of the central 68.27 percent of the truth inside the window is below 1 MeV for psi(2S)
             and for Upsilon(1S).
  PT4 (0.6)  share of the truth's weight inside the window that lies more than 30 MeV below the pole (the
             radiation tail): 2 to 6 percent for psi(2S), 4 to 10 percent for Upsilon(1S).
  (PT5, on the half widths of the outputs against the data, is written in plot_ni_truth.py.)
usage: NI_LINE=psi2S NI_MODE=real python -B ni_truth.py
       -> D:/otus_program_data/probe_cache/network_interpolation_2026-12-04/ni_truth_<line>.npz, ni_truth_<line>.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ni_model as NM  # noqa: E402  (reads NI_LINE, NI_MODE; no run on import)

HM, NI, GG, torch, H = NM.HM, NM.NI, NM.GG, NM.torch, NM.H
LINE, MODE, TAG, CACHE, RES, REG, CHARM = NM.LINE, NM.MODE, NM.TAG, NM.CACHE, NM.RES, NM.REG, NM.CHARM
F64 = torch.float64
WINDOW = {"Jpsi": (2.95, 3.25), "psi2S": (3.5661, 3.8061), "Y1S": (9.2103, 9.7103), "Y2S": (10.02326 - 0.25, 10.02326 + 0.25),
          "Y3S": (10.3552 - 0.25, 10.3552 + 0.25), "Z": (81.0, 101.0)}[LINE]
MICRO = 1e-3 if LINE == "Z" else 2e-5
POLE = H.POLES[LINE]


def gen_mass(pre, m_mu):
    """Mass of the generated pair: ni_core.mass with the generated pT, eta and opening angle in phi."""
    mm = m_mu * m_mu
    gp, gn, ep, en = pre["gpt_p"], pre["gpt_n"], pre["eg_p"], pre["eg_n"]
    cd = torch.as_tensor(np.cos(pre["d_gen"]), dtype=F64, device=gp.device)
    e1 = torch.sqrt(gp * gp * torch.cosh(ep) ** 2 + mm)
    e2 = torch.sqrt(gn * gn * torch.cosh(en) ** 2 + mm)
    return torch.sqrt(torch.clamp(2.0 * mm + 2.0 * (e1 * e2 - gp * gn * (cd + torch.sinh(ep) * torch.sinh(en))), min=0.0))


def pool_mass(pool, lo, n, m_mu):
    """The same mass in float64 numpy from the pool's own arrays (before any rotation), pairs lo .. lo + n."""
    n0 = int(pool["n"])
    a = lambda k, s: np.asarray(pool[k][s + lo:s + lo + n], dtype=np.float64)
    p1, p2, e1, e2, f1, f2 = a("gpt", 0), a("gpt", n0), a("eta", 0), a("eta", n0), a("phi", 0), a("phi", n0)
    mm = m_mu * m_mu
    en1, en2 = np.sqrt(p1 * p1 * np.cosh(e1) ** 2 + mm), np.sqrt(p2 * p2 * np.cosh(e2) ** 2 + mm)
    return np.sqrt(np.clip(2.0 * mm + 2.0 * (en1 * en2 - p1 * p2 * (np.cos(f1 - f2) + np.sinh(e1) * np.sinh(e2))), 0.0, None))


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
    nmic = int(round((WINDOW[1] - WINDOW[0]) / MICRO))
    kern = GG.S["kernel"]
    saved = kern.cmap.clone()
    maps = NI.load_map(NM.MAP_JSON)
    x = T(np.load(NM.fields_file())["wide_n2p0"])
    hT = torch.zeros(2, nrow, H.NPT, nf, dtype=F64, device=dev)
    hN = torch.zeros(2, nrow, H.NPT, nf, dtype=F64, device=dev)
    hM = torch.zeros(nrow, H.NPT, nmic, dtype=F64, device=dev)
    is_onia = RES == "J"
    if CHARM:
        import ds_pass as P
        pnet, psc = P.load_net(os.path.join(NM.DS, "ds_pass_net.pt"))
        tb = json.load(open(os.path.join(HERE, "ni_pass_table.json"), encoding="utf-8"))
        rr = tb["resonances"][LINE]
        tab = torch.ones(2, nrow + 1, dtype=F64, device=dev)
        for k, c in enumerate(tb["cells"]):
            if c in cells:
                tab[0, cells.index(c)], tab[1, cells.index(c)] = rr["used_D_negative_by_cell"][k], rr["used_D_positive_by_cell"][k]

    def selected(b, p1, p2):
        ok = b >= 0
        if is_onia:
            ok = ok & (torch.minimum(p1, p2) >= HM.STEPS[0]) & (torch.maximum(p1, p2) >= HM.STEPS[1])
        return ok

    def fill(h, b, mass, p1, p2, cd, w):
        """ni_model.fill, word for word: the pair-pT bin is the reconstructed one whatever mass is histogrammed."""
        ok = selected(b, p1, p2) & (mass >= float(ed[0])) & (mass < float(ed[-1]))
        ptp = torch.sqrt(torch.clamp(p1 * p1 + p2 * p2 + 2.0 * p1 * p2 * cd, min=0.0))
        ipt = torch.clamp(torch.searchsorted(pte, ptp.contiguous(), right=True) - 1, 0, H.NPT - 1)
        im = torch.clamp(torch.searchsorted(edt, mass.contiguous(), right=True) - 1, 0, nf - 1)
        flat = ((b * H.NPT + ipt) * nf + im)[ok]
        ww = w[ok]
        h[0].view(-1).index_add_(0, flat, ww)
        h[1].view(-1).index_add_(0, flat, ww * ww)

    def fill_micro(b, mass, p1, p2, cd, w):
        ok = selected(b, p1, p2) & (mass >= WINDOW[0]) & (mass < WINDOW[1])
        ptp = torch.sqrt(torch.clamp(p1 * p1 + p2 * p2 + 2.0 * p1 * p2 * cd, min=0.0))
        ipt = torch.clamp(torch.searchsorted(pte, ptp.contiguous(), right=True) - 1, 0, H.NPT - 1)
        im = torch.clamp(((mass - WINDOW[0]) / MICRO).to(torch.int64), 0, nmic - 1)
        hM.view(-1).index_add_(0, ((b * H.NPT + ipt) * nmic + im)[ok], w[ok])

    ka, sums = {}, {"w": 0.0, "pairs": 0}
    try:
        kern.cmap.zero_()
        for bi, (pool, wv, seedl) in enumerate(HM.blocks()):
            sums["w"] += float(np.sum(wv))
            sums["pairs"] += int(pool["n"])
            Pd = GG.pool_to_device(pool)
            wall = T(wv)
            idx, sl = np.arange(int(pool["n"]), dtype=np.int64), [int(s) for s in seedl]
            m = GG.make_model(RES, Pd, idx, sl, n_rep=1, weights=None)
            off = 0
            with torch.no_grad():
                for ci, ch in enumerate(m["chunks"]):
                    n = int(ch["n"])
                    w = wall[off:off + n]
                    pre = NI.prep(ch, GG.group4(ch["eta"]), maps)
                    pp, pn, cosd, good = NI.kin(pre, x, "all")
                    mrec = NI.mass(pre, pp, pn, cosd, f.M_MU)
                    b = NM.rows_of(pre, pp, pn, good)
                    if CHARM:
                        g = lambda k: pre[k].cpu().numpy()
                        if NM.PASS_KINDS[0] == "map":
                            w = w * T(P.predict(pnet, P.features(pre["d_gen"], g("gpt_p"), g("gpt_n"), g("eg_p"), g("eg_n"), psc)))
                        else:
                            w = w * tab[torch.as_tensor((pre["d_gen"] >= 0).astype(np.int64), device=dev), b]
                    mgen = gen_mass(pre, f.M_MU)
                    fill(hN, b, mrec, pp, pn, cosd, w)
                    fill(hT, b, mgen, pp, pn, cosd, w)
                    fill_micro(b, mgen, pp, pn, cosd, w)
                    if bi == 0 and ci == 0:
                        d = np.abs(mgen.cpu().numpy() - pool_mass(pool, off, n, f.M_MU))
                        ka["KT2"] = {"pairs": n, "largest_difference_GeV": float(d.max()), "pass": bool(d.max() < 2e-5)}
                    off += n
            GG.free(m)
            del Pd, wall
            torch.cuda.empty_cache()
            HM.tl("block %d, %d pairs, %.0f s" % (bi, pool["n"], time.time() - t0))
    finally:
        kern.cmap.copy_(saved)
    hTn, hNn, hMn = hT.cpu().numpy(), hN.cpu().numpy(), hM.cpu().numpy()
    z0 = np.load(os.path.join(CACHE, "ni_%s%s.npz" % (LINE, TAG)))
    rel = [float(np.abs(hNn[k] - z0["N"][k]).max() / z0["N"][k].max()) for k in (0, 1)]
    ka["KT0"] = {"largest_relative_difference_w_and_w2": rel, "pass": bool(max(rel) < 1e-9)}
    mic = hMn.sum(axis=(0, 1))
    cen = WINDOW[0] + MICRO * (np.arange(nmic) + 0.5)
    cdf = np.cumsum(mic) / mic.sum()
    q = np.interp([0.158655, 0.5, 0.841345], cdf, cen + 0.5 * MICRO)
    line = 0.050 if LINE == "Z" else 0.001
    ka["KT1"] = {"median_GeV": float(q[1]), "pole_GeV": POLE, "difference_MeV": float(1e3 * (q[1] - POLE)), "line_MeV": 1e3 * line, "pass": bool(abs(q[1] - POLE) < line)}
    share = lambda sel: float(mic[sel].sum() / mic.sum())
    read = {"window_GeV": list(WINDOW), "weight_in_window": float(mic.sum()), "half_width_68_MeV": float(1e3 * 0.5 * (q[2] - q[0])),
            "share_within_3_MeV_of_the_pole": share(np.abs(cen - POLE) < 0.003), "share_more_than_30_MeV_below_the_pole": share(cen < POLE - 0.030),
            "share_more_than_30_MeV_above_the_pole": share(cen > POLE + 0.030)}
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(os.path.join(CACHE, "ni_truth_%s%s.npz" % (LINE, TAG)), cells=np.array(cells), edges=ed, ptedges=H.PTE, T=hTn,
                        micro=hMn.astype(np.float32), micro_window=np.array(WINDOW), micro_width=np.array(MICRO))
    out = {"label": "probe; truth-level spectrum of the template's pairs; display only", "line": LINE, "mode": MODE, "cells": list(cells),
           "known_answers": ka, "truth_inside_the_window": read, "pairs": sums["pairs"], "weight_sum": sums["w"],
           "total_truth_in_region": float(hTn[0].sum()), "total_output_in_region": float(hNn[0].sum()), "wall_s": time.time() - t0}
    json.dump(out, open(os.path.join(HERE, "ni_truth_%s%s.json" % (LINE, TAG)), "w", encoding="utf-8"), indent=1)
    HM.tl(json.dumps({k: out[k] for k in ("known_answers", "truth_inside_the_window", "total_truth_in_region", "total_output_in_region", "wall_s")}))


if __name__ == "__main__":
    main()
