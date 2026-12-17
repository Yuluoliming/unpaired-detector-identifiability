# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): which muon of a Z pair is the harder one, in the data and in
the two truth samples after the frozen kernel.  Ziqing, 2026-11-28: measure first.

    R = (pT_f - pT_b) / (pT_f + pT_b),
f the muon that goes more along the pair (the larger eta * sign of the pair's rapidity), b the other.
R uses the two pT and the two eta only.  The mass enters as the window 81 to 101 GeV and is not looked at; the
charge is not used at all (the charge statistic of the data is not to be read before its criteria are fixed).

At generator level (d_shift_anatomy3.py) R of the new sample (PYTHIA 8 alone) is about 1.6 times R of the old
pool (generator level of the full simulation, MadGraph + PYTHIA 6), in every range of the pair pT.

Data: dimuon_pairs_v1, opposite-sign pairs, exactly two muons in the event (as the fit counts them), the six Z
cells, mass 81 to 101 GeV.  Models: both truth samples through g3fit3_gpu at theta = 0, same cells and window.
One number: f from  R_data = R_old + f (R_new - R_old)  over the ranges of the pair pT (weighted least squares):
f = 0 is the old pool, f = 1 is PYTHIA alone.  Main reading: both muons above 25 GeV, where the dimuon trigger
(17 and 8 GeV) is flat.

Not in the models: the trigger and its dependence on eta, the background (about 1.4% of the pairs in the
window), the difference between the detector and the kernel (parts in a thousand on pT).  The old pool carries
the reconstruction of the simulation; the new sample carries none.

Written before looking (2026-11-28, 04:47):
 Q1  the kernel changes R of each sample by less than 5% of its generator-level value (0.0167 and 0.0296, all
     pairs, no cut).  Probability 0.7.
 Q2  both muons above 25 GeV: f between -0.3 and +0.5 (the data are nearer the sample with matrix elements).
     Probability 0.6.
 Q3  f with the cut at 20, 25 and 30 GeV agrees within 2 errors, and so does f with any number of muons in the
     event.  Probability 0.6.

FIRST RUN (04:46; r_on_data_stdout_first_run.txt): Q1, Q2, Q3 right; f = +0.157 +- 0.018 with the cut at 25 GeV.
The error was too small: the old pool's 812,985 pairs were each drawn 8 times and counted as independent, though
R is fixed almost entirely at generator level.  From the second run on the old pool's errors are multiplied by
sqrt(8) (ERR_SCALE).  The central values do not change.

usage: python -B r_on_data.py     (GPU)
"""
import glob
import json
import os
import sys

import numpy as np
import torch

os.environ.setdefault("G3FIT3_GPU_RNG", "torch")
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "task_book", "G3_payload"))
sys.path.insert(0, os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"))
import g3fit3 as G3  # noqa: E402
import g3fit3_gpu as GG  # noqa: E402
from otus_fastsim.anchors import cells as grid  # noqa: E402

PAIRS = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", "dimuon_pairs_v1")
CELLS = (4, 8, 9, 13, 14, 19)
QT = np.array([0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 1e9])
YB = np.array([0.0, 0.8, 1.6, 2.4])
CUTS = (0.0, 20.0, 25.0, 30.0)
OLD_DRAWS = 8
ERR_SCALE = {"old": np.sqrt(OLD_DRAWS)}      # the draws of one generator pair are not independent in R


def r_of(p1, e1, p2, e2, pz):
    first = (e1 - e2) * np.sign(pz) > 0
    return np.where(first, p1 - p2, p2 - p1) / (p1 + p2)


def data(two_muons):
    out = {k: [] for k in ("R", "qt", "absy", "lo")}
    for p in sorted(glob.glob(os.path.join(PAIRS, "part-*.npz"))):
        with np.load(p) as d:
            k = (d["m"] >= 81.0) & (d["m"] < 101.0)
            if two_muons:
                k &= d["nMuon"] == 2
            p1, e1, p2, e2 = (d[x][k].astype(np.float64) for x in ("pt1", "eta1", "pt2", "eta2"))
            qt, y = d["pt"][k].astype(np.float64), d["y"][k].astype(np.float64)
        ok = np.isin(np.asarray(grid.assign(p1, e1, p2, e2)["cell"]), CELLS)
        out["R"].append(r_of(p1, e1, p2, e2, y)[ok])        # the sign of the rapidity is the sign of pz
        out["qt"].append(qt[ok])
        out["absy"].append(np.abs(y[ok]))
        out["lo"].append(np.minimum(p1, p2)[ok])
    return {k: np.concatenate(v) for k, v in out.items()}


def model(pool, seed, n_rep):
    """Selected pairs of a truth sample after the kernel (theta = 0): R, pair pT, |y|, softer muon pT."""
    P = GG.pool_to_device(pool)
    m = GG.make_model("Z", P, np.arange(pool["n"]), seed, n_rep=n_rep)
    par = GG.G.par4(None)
    out = {k: [] for k in ("R", "qt", "absy", "lo")}
    with torch.no_grad():
        for ch in m["chunks"]:
            n = ch["n"]
            b, mass, p1, p2 = GG.chunk_entries("Z", ch, par)
            e1, e2 = ch["eta_r"][:n].to(torch.float64), ch["eta_r"][n:].to(torch.float64)
            sel = (b >= 0) & (mass >= 81.0) & (mass < 101.0)
            pz = p1 * torch.sinh(e1) + p2 * torch.sinh(e2)
            en = p1 * torch.cosh(e1) + p2 * torch.cosh(e2)
            qt = torch.sqrt(torch.clamp(p1 * p1 + p2 * p2 + 2.0 * p1 * p2 * ch["cdphi"], min=0.0))
            first = (e1 - e2) * torch.sign(pz) > 0
            r = torch.where(first, p1 - p2, p2 - p1) / (p1 + p2)
            absy = (0.5 * torch.log((en + pz) / (en - pz))).abs()
            for k, v in (("R", r), ("qt", qt), ("absy", absy), ("lo", torch.minimum(p1, p2))):
                out[k].append(v[sel].cpu().numpy())
    GG.free(m)
    return {k: np.concatenate(v) for k, v in out.items()}


def mean(x, scale=1.0):
    return [float(x.mean()), float(scale * x.std(ddof=1) / np.sqrt(x.size))] if x.size > 1 else [float("nan"), float("nan")]


def table(sets, cut):
    rows = {"all": {}, "by_pair_pt": [], "by_abs_y": []}
    keep = {k: v["lo"] >= cut for k, v in sets.items()}
    rows["all"] = {k: mean(v["R"][keep[k]], ERR_SCALE.get(k, 1.0)) + [int(keep[k].sum())] for k, v in sets.items()}
    for key, edges, name in (("qt", QT, "by_pair_pt"), ("absy", YB, "by_abs_y")):
        for lo, hi in zip(edges[:-1], edges[1:]):
            row = {"range": [float(lo), float(hi)]}
            for k, v in sets.items():
                m = keep[k] & (v[key] >= lo) & (v[key] < hi)
                row[k] = mean(v["R"][m], ERR_SCALE.get(k, 1.0)) + [float(m.sum() / keep[k].sum())]
            rows[name].append(row)
    return rows


def f_of(rows, d="data", o="old", w="new"):
    num = den = 0.0
    for r in rows["by_pair_pt"]:
        dd, sd = r[d][0] - r[o][0], np.hypot(r[d][1], r[o][1])
        dm = r[w][0] - r[o][0]
        if np.isfinite(dd) and np.isfinite(dm) and sd > 0:
            num += dd * dm / sd ** 2
            den += dm * dm / sd ** 2
    return [num / den, 1.0 / np.sqrt(den)]


def show(name, rows, keys):
    print("--- %s ---" % name)
    print("   all pairs: " + " ; ".join("%s %+.5f ± %.5f (%d)" % (k, *rows["all"][k]) for k in keys))
    for r in rows["by_pair_pt"]:
        print("   pair pT %3g to %-5g " % tuple(r["range"]) + " ; ".join("%s %+.5f ± %.5f [%.3f]" % (k, *r[k]) for k in keys))
    for r in rows["by_abs_y"]:
        print("   |y| %3g to %-3g     " % tuple(r["range"]) + " ; ".join("%s %+.5f ± %.5f [%.3f]" % (k, *r[k]) for k in keys))


def main():
    GG.setup()
    old = G3.load_pool_z(os.path.join(ROOT, "studies", "G3-r", "parts", "pool_Z.npz"))
    files = sorted(glob.glob("D:/otus_program_data/ZTG1/part_*.bin"))[:12]
    a = np.concatenate([np.fromfile(p, dtype=np.float32).reshape(-1, 16) for p in files])
    cat = lambda i, j: np.concatenate([a[:, i], a[:, j]])
    new = {"n": int(a.shape[0]), "q": (-cat(6, 10)).astype(np.int8), "pt": cat(3, 7).astype(np.float32), "gpt": cat(3, 7).astype(np.float64),
           "eta": cat(4, 8).astype(np.float32), "phi": cat(5, 9).astype(np.float32)}
    del a
    sets = {"data": data(True), "old": model(old, [74160001], OLD_DRAWS), "new": model(new, [74160002], 1)}
    data_all = data(False)
    res = {"pairs": {k: int(v["R"].size) for k, v in sets.items()}, "pairs_data_any_number_of_muons": int(data_all["R"].size), "cuts": {}, "f": {}}
    print("selected pairs: " + json.dumps(res["pairs"]) + " ; data with any number of muons: %d" % data_all["R"].size)
    for cut in CUTS:
        rows = table(sets, cut)
        res["cuts"]["softer_muon_above_%g" % cut] = rows
        show("softer muon above %g GeV   (mean R ± error [share of the pairs])" % cut, rows, ("data", "old", "new"))
        f = f_of(rows)
        res["f"]["softer_muon_above_%g" % cut] = f
        print("   f = %+.3f ± %.3f     (0: the old pool, 1: PYTHIA alone)" % tuple(f))
    rows = table({"data": data_all, "old": sets["old"], "new": sets["new"]}, 25.0)
    res["f"]["softer_muon_above_25_any_number_of_muons"] = f_of(rows)
    print("any number of muons in the event, cut 25: data all pairs %+.5f ± %.5f ; f = %+.3f ± %.3f" % (*rows["all"]["data"][:2], *res["f"]["softer_muon_above_25_any_number_of_muons"]))
    with open(os.path.join(HERE, "r_on_data.json"), "w", encoding="utf-8", newline="\n") as fo:
        json.dump(res, fo, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
