# -*- coding: utf-8 -*-
"""The J/psi table engine with the pass weight and a mass histogram (probe).

Label: probe; my implementation (Fable).  A copy of probes/2026-12-03_jpsi_table_cut_after_kernel/jtc_engine.py:run
with two additions (everything else, the spec names and the sums included, is the original's):
  OPT["pass"]   every weight of a pair is multiplied by its pass probability (tp_term.pass_weight)
  OPT["hist"]   (theta id, spec): the weighted mass histogram of that spec per cell on the layer's 95 bins of
                2.60 to 3.55 GeV, kept in LAST["hist"] (12 cells of ALL_J x 95); it becomes the model's share f_J
  OPT["dtable"] {"edges": [...], "T": {cell: [...]}}: the weight of every pair that lands in that cell is multiplied
                by the table's value in the bin of its generated signed D = phi(mu-) - phi(mu+) (the signed opening
                angle put in the data's proportion; tp_ordering.py; two bins = one factor per charge ordering)
  OPT["dhist"]  edges: LAST["d_rows"] (cells, bins, 2) holds, for the spec OPT["hist"], the window sums of the
                weight before and after the pass probability per bin of the generated signed D
  OPT["split"]  every row is split by the sign of the generated D = phi(mu-) - phi(mu+): the sums come back keyed
                (cell, 0) for D < 0 and (cell, 1) for D >= 0, and LAST["pass_rows"] holds, for the spec OPT["hist"],
                the window sums of w, w eps, w qv, w eps qv, w m, w eps m (w: the weight before the pass
                probability eps; rows as the sums; without the split the rows are the cells), and
                LAST["kin_rows"] (rows, KIN, 2) the window sums of w k and w eps k for the kinematic quantities
                KIN (corrected pT of the softer and harder muon, their generated |eta|, the generated |D|,
                1 where the softer muon is the positive one)
The direction term is not here: it sits in the wrapped g3fit3_gpu.chunk_entries (tp_term.install).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_jpsi_table_cut_after_kernel"))
sys.path.insert(0, HERE)
import jtc_engine as E0  # noqa: E402
import tp_term as TT  # noqa: E402

C, torch = E0.C, E0.torch
PRIORS, M0, SUMS, PREV = E0.PRIORS, E0.M0, E0.SUMS, E0.PREV
parse, moments_of, theta_vec, blocks_from_files = E0.parse, E0.moments_of, E0.theta_vec, E0.blocks_from_files
STEP_LO, STEP_HI = E0.STEP_LO, E0.STEP_HI
OPT = {"pass": False, "hist": None, "split": False, "dtable": None, "dhist": None}
KIN = ("one", "qv", "mass", "inv_pt_soft", "inv_pt_hard", "abs_eta_soft", "abs_eta_hard", "abs_D", "soft_is_plus")
LAST = {}


def run(blocks, thetas, jobs, smear=True, log=None):
    import g3fit3_gpu as GG
    import kbackend as KB
    BL = KB.BL
    s = BL.SETUP["J"]
    cells = BL.ALL_J
    nc = len(cells)
    per = 12
    if "ready" not in C._GG:
        GG.setup()
        C._GG["ready"] = True
    TT.install(GG)
    dev = GG.S["dev"]
    win = torch.as_tensor(np.array([s["win"][0], s["win"][1]]), device=dev)
    edges = torch.as_tensor(np.asarray(s["edges"], dtype=np.float64), device=dev)
    nb = edges.numel() - 1
    split = bool(OPT.get("split"))
    nrow = nc * (2 if split else 1)
    hist = torch.zeros(nrow * nb, dtype=torch.float64, device=dev)
    pacc = torch.zeros(nrow, 6, dtype=torch.float64, device=dev)          # window sums of w, w eps, w qv, w eps qv, w m, w eps m
    kacc = torch.zeros(nrow, len(KIN), 2, dtype=torch.float64, device=dev)  # window sums of w k and w eps k, k in KIN
    dtab = ded = None
    if OPT.get("dtable"):
        ded = torch.as_tensor(np.asarray(OPT["dtable"]["edges"], dtype=np.float64), device=dev)
        dtab = torch.ones(nc, ded.numel() - 1, dtype=torch.float64, device=dev)
        for c_, v_ in OPT["dtable"]["T"].items():
            dtab[list(cells).index(int(c_))] = torch.as_tensor(np.asarray(v_, dtype=np.float64), device=dev)
    dhe = dacc = None
    if OPT.get("dhist") is not None:
        dhe = torch.as_tensor(np.asarray(OPT["dhist"], dtype=np.float64), device=dev)
        dacc = torch.zeros(nc * (dhe.numel() - 1), 2, dtype=torch.float64, device=dev)
    pars = {t: GG.G.par4(v) for t, v in thetas.items()}
    acc = {}
    for t, specs in jobs.items():
        for sp in specs:
            acc[(t, sp)] = torch.zeros(nrow, 7 if parse(sp)["wsq"] else 6, dtype=torch.float64, device=dev)
    psum = [0.0, 0.0]
    for bi, (pool, extras, seedlist) in enumerate(blocks):
        P = GG.pool_to_device(pool)
        n_pool = int(pool["n"])
        m = GG.make_model("J", P, np.arange(n_pool, dtype=np.int64), [int(v) for v in seedlist], n_rep=1, weights=None)
        ext = {k: torch.as_tensor(np.ascontiguousarray(v), device=dev) for k, v in extras.items()}
        off = 0
        with torch.no_grad():
            for ch in m["chunks"]:
                n = int(ch["n"])
                if not smear:
                    ch["r"] = torch.zeros_like(ch["r"])
                    ch["center"] = torch.zeros_like(ch["center"])
                eps = TT.pass_weight(ch) if OPT["pass"] else None
                need_d = split or dtab is not None or dhe is not None
                dgen = torch.as_tensor(TT.get_pre(ch)["d_gen"], device=dev) if need_d else None
                osplit = (dgen >= 0).long() * nc if split else None
                tbin = torch.bucketize(dgen, ded[1:-1].contiguous(), right=True) if dtab is not None else None
                hbin = torch.bucketize(dgen, dhe[1:-1].contiguous(), right=True) if dhe is not None else None
                g1, g2 = ch["gpt"][:n], ch["gpt"][n:]
                lo_g, hi_g = torch.minimum(g1, g2), torch.maximum(g1, g2)
                idxpar = (torch.arange(n, device=dev) + off) % 2
                for t, specs in jobs.items():
                    b, mass, p1, p2 = GG.chunk_entries("J", ch, pars[t])
                    ok0 = (b >= 0) & (mass >= float(s["edges"][0])) & (mass < float(s["edges"][-1]))
                    lo_r, hi_r = torch.minimum(p1, p2), torch.maximum(p1, p2)
                    cuts = {"none": ok0,
                            "after": ok0 & (lo_r >= STEP_LO) & (hi_r >= STEP_HI),
                            "gen": ok0 & (lo_g >= STEP_LO) & (hi_g >= STEP_HI)}
                    row0 = torch.div(b, per, rounding_mode="floor")
                    wfac = dtab[row0.clamp(min=0), tbin] if dtab is not None else None
                    row = row0 + osplit if split else row0
                    qv = torch.where(ch["pos1"], 1.0 / p1 - 1.0 / p2, 1.0 / p2 - 1.0 / p1)
                    x = mass - M0
                    for sp in specs:
                        d = parse(sp)
                        ok = cuts[d["cut"]]
                        if d["par"] == "ev":
                            ok = ok & (idxpar == 0)
                        elif d["par"] == "od":
                            ok = ok & (idxpar == 1)
                        w = ext[d["w"]][off:off + n]
                        if wfac is not None:
                            w = w * wfac
                        if eps is not None:
                            if (t, sp) == OPT["hist"]:
                                psum[0] += float(torch.where(ok, w, torch.zeros_like(w)).sum())
                                psum[1] += float(torch.where(ok, w * eps, torch.zeros_like(w)).sum())
                                inw0 = ok & (mass >= win[0]) & (mass < win[1])
                                for jc, col in enumerate((w, w * eps, w * qv, w * eps * qv, w * mass, w * eps * mass)):
                                    pacc[:, jc].index_add_(0, row[inw0], col[inw0])
                                if dhe is not None:
                                    fl = row0[inw0] * (dhe.numel() - 1) + hbin[inw0]
                                    dacc[:, 0].index_add_(0, fl, w[inw0])
                                    dacc[:, 1].index_add_(0, fl, (w * eps)[inw0])
                                e1, e2 = ch["eta"][:n].abs(), ch["eta"][n:].abs()
                                first_soft = p1 < p2
                                dabs = torch.as_tensor(np.abs(TT.get_pre(ch)["d_gen"]), device=dev)
                                kins = (torch.ones_like(w), qv, mass, 1.0 / lo_r, 1.0 / hi_r, torch.where(first_soft, e1, e2),
                                        torch.where(first_soft, e2, e1), dabs, torch.where(ch["pos1"] == first_soft, torch.ones_like(w), torch.zeros_like(w)))
                                for jc, col in enumerate(kins):
                                    kacc[:, jc, 0].index_add_(0, row[inw0], (w * col)[inw0])
                                    kacc[:, jc, 1].index_add_(0, row[inw0], (w * eps * col)[inw0])
                            w = w * eps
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
                        if (t, sp) == OPT["hist"]:
                            ib = torch.clamp(torch.searchsorted(edges, mass[ok].contiguous(), right=True) - 1, 0, nb - 1)
                            hist.index_add_(0, row[ok] * nb + ib, w[ok])
                off += n
        GG.free(m)
        TT.STATE["last"] = None
        del P, ext
        torch.cuda.empty_cache()
        if log:
            log(bi, n_pool)
    out = {}
    for k, a in acc.items():
        a = a.cpu().numpy()
        nm = SUMS if a.shape[1] == 6 else ("w2", "w2x", "w2x2", "w2x3", "w2x4", "w2q", "w2q2")
        if split:
            out[k] = {(int(c), o): {nm[j]: float(a[i + o * nc, j]) for j in range(a.shape[1])} for o in (0, 1) for i, c in enumerate(cells)}
        else:
            out[k] = {int(c): {nm[j]: float(a[i, j]) for j in range(a.shape[1])} for i, c in enumerate(cells)}
    LAST["hist"] = hist.reshape(nrow, nb).cpu().numpy()
    LAST["pass_rows"] = pacc.cpu().numpy()
    LAST["kin_rows"] = kacc.cpu().numpy()
    LAST["d_rows"] = dacc.reshape(nc, -1, 2).cpu().numpy() if dacc is not None else None
    LAST["cells"] = tuple(int(c) for c in cells)
    LAST["pass_sums"] = psum
    return out
