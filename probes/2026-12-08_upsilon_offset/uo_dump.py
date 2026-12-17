# -*- coding: utf-8 -*-
"""Per-pair dump of the main model N for one line (probe; one implementation; sandbox seeds; GPU).
Label: probe; one implementation; sandbox numbers.  Written 2026-12-08.

Why.  U4 (radiation) and U5 (gun kinematics) re-weight the model's pairs; the stored templates are histograms
(cell row x pair-pT class x fine mass) and carry no per-pair information.  This script runs the same chain as
ni_truth.py (same blocks, pair weights, kernel draws, fields "wide_n2p0", direction term "all", split on, and for the
J/psi the pass weight of the map) and keeps, for every pair that enters the template of variant N:
  b (row), mrec (reconstructed mass), mgen (generated mass after radiation), ptp (reconstructed pair pT),
  pp, pn (corrected pT of mu+ and mu-), ep, en (reconstructed eta), w (pair weight incl. pass weight)
Known answer (written before the first run): histogramming the dumped pairs with weight w as ni_model.fill does
reproduces the stored template ni_<line>.npz variant N: largest |difference| below 1e-9 of the largest bin, sums of
w and of w^2.
Amendment (2026-12-08, for U6): also keeps cosd and sind (cos, sin of the pair's final phi opening angle; the copy of the angle
is checked against ni_core.kin's cosd: largest difference below 1e-10).
usage: NI_LINE=Y1S NI_MODE=real python -B uo_dump.py   (lines Y1S, Y2S, Y3S, Jpsi)
       -> D:/otus_program_data/probe_cache/upsilon_offset_2026-12-08/dump_<line>.npz, uo_dump_<line>.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "2026-12-04_network_interpolation"))
import ni_model as NM  # noqa: E402  (reads NI_LINE, NI_MODE; no run on import)
import ni_truth as NT  # noqa: E402  (gen_mass)

HM, NI, GG, torch, H = NM.HM, NM.NI, NM.GG, NM.torch, NM.H
LINE, RES, REG, CHARM = NM.LINE, NM.RES, NM.REG, NM.CHARM
F64 = torch.float64
OUT = "D:/otus_program_data/probe_cache/upsilon_offset_2026-12-08"


def sin_cos_dphi(pre, x, cosd_ref):
    """cos and sin of the pair's final opening angle in phi, D' = a + dl, as ni_core.kin('all', split on) builds it (copy, for the sign)."""
    rot = {}
    for s, q in (("p", 1.0), ("n", -1.0)):
        r, c, corr = pre["r_" + s], pre["c_" + s], pre["corr_" + s]
        rho = r - c
        K = x[2 * NI.NG + pre["row_" + s]]
        drive = torch.where(corr, rho * (1.0 + K), rho)
        rot[s] = q * pre["lev_" + s] * drive
    dl = rot["n"] - rot["p"]
    ca, sa = pre["cos_split"], pre["sin_split"]
    cs, sn = ca * torch.cos(dl) - sa * torch.sin(dl), sa * torch.cos(dl) + ca * torch.sin(dl)
    return cs, sn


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
    x = T(np.load(NM.fields_file())["wide_n2p0"])
    hN = torch.zeros(2, nrow, H.NPT, nf, dtype=F64, device=dev)
    is_onia = RES == "J"
    if CHARM:
        import ds_pass as P
        pnet, psc = P.load_net(os.path.join(NM.DS, "ds_pass_net.pt"))
    acc = {k: [] for k in ("b", "mrec", "mgen", "ptp", "pp", "pn", "ep", "en", "w", "cosd", "sind")}
    kc = 0.0

    def selected(b, p1, p2):
        ok = b >= 0
        if is_onia:
            ok = ok & (torch.minimum(p1, p2) >= HM.STEPS[0]) & (torch.maximum(p1, p2) >= HM.STEPS[1])
        return ok

    try:
        kern.cmap.zero_()
        for bi, (pool, wv, seedl) in enumerate(HM.blocks()):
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
                        w = w * T(P.predict(pnet, P.features(pre["d_gen"], g("gpt_p"), g("gpt_n"), g("eg_p"), g("eg_n"), psc)))
                    mgen = NT.gen_mass(pre, f.M_MU)
                    cs_, sn_ = sin_cos_dphi(pre, x, cosd)
                    kc = max(kc, float((cs_ - cosd).abs().max()))
                    ok = selected(b, pp, pn) & (mrec >= float(ed[0])) & (mrec < float(ed[-1]))
                    ptp = torch.sqrt(torch.clamp(pp * pp + pn * pn + 2.0 * pp * pn * cosd, min=0.0))
                    ipt = torch.clamp(torch.searchsorted(pte, ptp.contiguous(), right=True) - 1, 0, H.NPT - 1)
                    im = torch.clamp(torch.searchsorted(edt, mrec.contiguous(), right=True) - 1, 0, nf - 1)
                    flat = ((b * H.NPT + ipt) * nf + im)[ok]
                    hN[0].view(-1).index_add_(0, flat, w[ok])
                    hN[1].view(-1).index_add_(0, flat, w[ok] * w[ok])
                    cpu = lambda a, dt: a[ok].cpu().numpy().astype(dt)
                    acc["b"].append(cpu(b, np.int8)); acc["mrec"].append(cpu(mrec, np.float64)); acc["mgen"].append(cpu(mgen, np.float64))
                    acc["ptp"].append(cpu(ptp, np.float64)); acc["pp"].append(cpu(pp, np.float64)); acc["pn"].append(cpu(pn, np.float64))
                    acc["ep"].append(cpu(pre["er_p"], np.float32)); acc["en"].append(cpu(pre["er_n"], np.float32)); acc["w"].append(cpu(w, np.float64))
                    acc["cosd"].append(cpu(cosd, np.float64)); acc["sind"].append(cpu(sn_, np.float64))
                    off += n
            GG.free(m)
            del Pd, wall
            torch.cuda.empty_cache()
            HM.tl("block %d, %d pairs, %.0f s" % (bi, pool["n"], time.time() - t0))
    finally:
        kern.cmap.copy_(saved)
    arr = {k: np.concatenate(v) for k, v in acc.items()}
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, "dump_%s.npz" % LINE), cells=np.array(cells), **arr)
    hNn = hN.cpu().numpy()
    z0 = np.load(os.path.join(NM.CACHE, "ni_%s.npz" % LINE))
    rel = [float(np.abs(hNn[k] - z0["N"][k]).max() / z0["N"][k].max()) for k in (0, 1)]
    ka = {"largest_relative_difference_w_and_w2": rel, "pass": bool(max(rel) < 1e-9),
          "cos_of_my_final_angle_vs_kin_largest_difference": kc, "pass_cos": bool(kc < 1e-10)}
    out = {"label": "probe; one implementation; sandbox numbers", "line": LINE, "pairs_dumped": int(arr["w"].size), "weight_dumped": float(arr["w"].sum()),
           "known_answer_dump_equals_stored_N": ka, "wall_s": time.time() - t0}
    json.dump(out, open(os.path.join(HERE, "uo_dump_%s.json" % LINE), "w", encoding="utf-8"), indent=1)
    HM.tl(json.dumps(out))


if __name__ == "__main__":
    main()
