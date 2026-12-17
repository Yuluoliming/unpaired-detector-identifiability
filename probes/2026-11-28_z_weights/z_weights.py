# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): the weights of the Z model sample ZTG1-r, as decided on
2026-11-28: decay angles to the coefficients measured by ATLAS (CMS as the cross-check), then the pair pT and
rapidity to the data, by the rule used for the J/psi.

    w = A(boson pT, |y|, the two decay angles before radiation)  x  T[pair pT, |y| after radiation]
 A  = f(angles; ATLAS coefficients of the bin) / f(angles; PYTHIA's own coefficients of the bin).  PYTHIA's own
      coefficients are measured on the 20 million events of the full phase space ("full" part of ZTG1-r), which
      are other events than the 73 files the weights are applied to.  ATLAS: A0 to A7, regularised, |y| < 2,
      boson mass 80 to 100 GeV; events beyond |y| = 2 keep A = 1.
 T  = data / model in bins of the pair pT and |y|, six cells, mass window, after the kernel.  The data's signal
      is opposite-sign minus k x same-sign (k per cell from ss_template.py).  T is applied by the generator-level
      bin of the row and matched at reconstruction level, three rounds.
The mass and the charge are in neither factor.

Readings.
 1  closure in the pair pT and |y| after the rounds.
 2  R = (pT_f - pT_b)/(pT_f + pT_b), both muons above 25 GeV, against the data's by ranges of the pair pT.
 3  the softer muon's pT spectrum, data's signal over model, normalised above 30 GeV: where it is flat the
    trigger no longer shapes it.  (Input to the pT boundary of the charge statistic; no charge is used.)
 4  the shifts of the twelve parameters against the full-simulation truth, as in d_shift_anatomy4.py.
 5  known answer through the kernel: 24 other files, given a made-up distortion (1 + pT/50)^-0.5 x (1 - 0.1 |y|),
    play the data; T is found on them; per cell and class, mean mass, variance and charge statistic of the
    model with the found T against the model with the true distortion applied row by row, in units of the
    data's statistical errors (from the model's moments and the data's count).  Line 0.32 (5% more error).

Written before looking (2026-11-28, 06:30):
 Z1  after three rounds the closure chi2 per bin of the pair pT and of |y| is below 2.  Probability 0.7.
 Z2  R by ranges of the pair pT: chi2 against the data below 15 for 6 ranges, with both factors.  Probability 0.6.
 Z3  the softer-muon ratio is flat within 2% from 20 GeV up, and falls below 0.9 somewhere under 10 GeV.
     Probability 0.5.
 Z4  known answer: every mean, variance and charge statistic within 0.32.  Probability 0.5.
 Z5  with both factors the shift of a is the same in the two groups within 3 statistical errors, and comes from
     the mean-mass rows.  Probability 0.6.

usage: python -B z_weights.py     (GPU)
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
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-28_z_truth_sample"))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-28_z_angular_coefficients"))
import g3fit3 as G3  # noqa: E402
import g3fit3_gpu as GG  # noqa: E402
import d_shift_anatomy as DA  # noqa: E402
import angular_weight as AW  # noqa: E402
from otus_fastsim.anchors import cells as grid  # noqa: E402

DATA = "D:/otus_program_data/ZTG1-r"
CELLS = (4, 8, 9, 13, 14, 19)
PT_E = np.array([0, 2, 4, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 65, 80, 100, 150, 1e9], dtype=np.float64)
Y_E = np.array([0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4])
NPT, NY = len(PT_E) - 1, len(Y_E) - 1
QT = np.array([0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 1e9])
SOFT_E = np.array([3.5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 25, 30, 35, 40, 45], dtype=np.float64)
LINE = 0.32


def tbin(pt, absy):
    return (np.clip(np.searchsorted(PT_E, pt, side="right") - 1, 0, NPT - 1) * NY + np.clip(np.searchsorted(Y_E, absy, side="right") - 1, 0, NY - 1))


def rows(files):
    return np.concatenate([np.fromfile(p, dtype=np.float32).reshape(-1, 22) for p in files])


def pool_of(a):
    cat = lambda i, j: np.concatenate([a[:, i], a[:, j]])
    return {"n": int(a.shape[0]), "q": cat(6, 10).astype(np.int8), "pt": cat(3, 7).astype(np.float32), "gpt": cat(3, 7).astype(np.float64),
            "eta": cat(4, 8).astype(np.float32), "phi": cat(5, 9).astype(np.float32)}


def own_coefficients(src):
    """PYTHIA's coefficients per (|y| bin, pT bin) of the measurement, from the full-phase-space files."""
    out = None
    files = sorted(glob.glob(os.path.join(DATA, "full_*.bin")))
    acc = {}
    a = rows(files)
    col = lambda i: a[:, i].astype(np.float64)
    c, phi, _ = AW.cs_angles(col(16), col(17), col(18), col(19), col(20), col(21))
    ip, iy, npt, ny = AW.binning(src, col(14), np.abs(col(15)))
    inwin = (col(11) >= 80.0) & (col(11) < 100.0)
    out = np.full((ny, npt, 8), np.nan)
    for j in range(ny):
        for k in range(npt):
            m = (iy == j) & (ip == k) & inwin
            if m.sum() >= 2000:
                out[j, k] = AW.moments(c[m], phi[m], np.ones(int(m.sum())))[0]
    return out, int(a.shape[0])


def angular(a, src, own):
    col = lambda i: a[:, i].astype(np.float64)
    c, phi, _ = AW.cs_angles(col(16), col(17), col(18), col(19), col(20), col(21))
    ip, iy, npt, ny = AW.binning(src, col(14), np.abs(col(15)))
    Hm, base, w = AW.harmonics(c, phi), 1.0 + c * c, np.ones(a.shape[0])
    for j in range(ny):
        for k in range(npt):
            m = (iy == j) & (ip == k)
            if not m.any() or not np.all(np.isfinite(own[j, k])):
                continue
            tgt = np.array([src[n]["value"][j][k] if n in src else own[j, k, i] for i, n in enumerate(AW.NAMES)])
            w[m] = np.clip((base[m] + (tgt[:, None] * Hm[:, m]).sum(axis=0)) / np.clip(base[m] + (own[j, k][:, None] * Hm[:, m]).sum(axis=0), 1e-3, None), 0.2, 5.0)
    return w


def kernel_pairs(pool, seed):
    """Selected pair-draws after the kernel: row index, cell row, pair pT, |y|, R, softer and harder muon pT."""
    P = GG.pool_to_device(pool)
    m = GG.make_model("Z", P, np.arange(pool["n"]), seed, n_rep=1, weights=np.arange(pool["n"], dtype=np.float64))
    par = GG.G.par4(None)
    out = {k: [] for k in ("idx", "row", "pt", "absy", "R", "lo")}
    with torch.no_grad():
        for ch in m["chunks"]:
            n = ch["n"]
            b, mass, p1, p2 = GG.chunk_entries("Z", ch, par)
            e1, e2 = ch["eta_r"][:n].to(torch.float64), ch["eta_r"][n:].to(torch.float64)
            sel = (b >= 0) & (mass >= 81.0) & (mass < 101.0)
            pz, en = p1 * torch.sinh(e1) + p2 * torch.sinh(e2), p1 * torch.cosh(e1) + p2 * torch.cosh(e2)
            qt = torch.sqrt(torch.clamp(p1 * p1 + p2 * p2 + 2.0 * p1 * p2 * ch["cdphi"], min=0.0))
            r = torch.where((e1 - e2) * torch.sign(pz) > 0, p1 - p2, p2 - p1) / (p1 + p2)
            for k, v in (("idx", ch["w"]), ("row", torch.div(b, 48, rounding_mode="floor").to(torch.float64)), ("pt", qt),
                         ("absy", (0.5 * torch.log((en + pz) / (en - pz))).abs()), ("R", r), ("lo", torch.minimum(p1, p2))):
                out[k].append(v[sel].cpu().numpy())
    GG.free(m)
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["idx"], out["row"] = np.rint(out["idx"]).astype(np.int64), np.rint(out["row"]).astype(np.int64)
    return out


def data_pairs(folder):
    out = {k: [] for k in ("row", "pt", "absy", "R", "lo")}
    for p in sorted(glob.glob(os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", folder, "part-*.npz"))):
        with np.load(p) as d:
            k = (d["m"] >= 81.0) & (d["m"] < 101.0) & (d["nMuon"] == 2)
            p1, e1, p2, e2 = (d[x][k].astype(np.float64) for x in ("pt1", "eta1", "pt2", "eta2"))
            qt, y = d["pt"][k].astype(np.float64), d["y"][k].astype(np.float64)
        cell = np.asarray(grid.assign(p1, e1, p2, e2)["cell"])
        ok = np.isin(cell, CELLS)
        first = (e1 - e2) * np.sign(y) > 0
        for key, v in (("row", np.searchsorted(CELLS, cell)), ("pt", qt), ("absy", np.abs(y)), ("R", np.where(first, p1 - p2, p2 - p1) / (p1 + p2)), ("lo", np.minimum(p1, p2))):
            out[key].append(v[ok])
    return {k: np.concatenate(v) for k, v in out.items()}


def find_table(target, kp, w_rows, gen_bin, rounds=3):
    """T by rounds: target is the data's signal histogram in (pair pT, |y|) at reconstruction level; kp the model's
    selected pair-draws; w_rows the row weights before T; gen_bin the generator-level bin of every row."""
    t = np.ones(NPT * NY)
    rb = tbin(kp["pt"], kp["absy"])
    for _ in range(rounds):
        hm = np.bincount(rb, weights=(w_rows * t[gen_bin])[kp["idx"]], minlength=NPT * NY)
        ok = (target > 50.0) & (hm > 0)
        ratio = np.where(ok, target / np.where(ok, hm, 1.0), 1.0)
        ratio = ratio / (ratio[ok] * hm[ok]).sum() * hm[ok].sum()
        t = t * ratio
    hm = np.bincount(rb, weights=(w_rows * t[gen_bin])[kp["idx"]], minlength=NPT * NY)
    return t, hm


def closure(target, hm, var_t):
    out = {}
    s = target.sum() / hm.sum()
    for name, ax in (("pair_pt", 1), ("abs_y", 0)):
        a, b_, v = target.reshape(NPT, NY).sum(axis=ax), hm.reshape(NPT, NY).sum(axis=ax) * s, var_t.reshape(NPT, NY).sum(axis=ax)
        out[name] = [float(np.sum((a - b_) ** 2 / np.clip(v, 1.0, None))), int(a.size)]
    return out


def wmean(x, w):
    sw = w.sum()
    mu = (w * x).sum() / sw
    return float(mu), float(np.sqrt((w * w * (x - mu) ** 2).sum()) / sw)


def main():
    with open(os.path.join(ROOT, "probes", "2026-11-28_z_angular_coefficients", "coefficients.json"), encoding="utf-8") as f:
        tab = json.load(f)
    with open(os.path.join(ROOT, "probes", "2026-11-28_background_unified", "ss_template.json"), encoding="utf-8") as f:
        sst = json.load(f)["data"]["Z"]
    k_cell = np.array([sst[str(c)]["share_k_linear"] / sst[str(c)]["SS_over_OS"] for c in CELLS])
    res = {"k_same_sign_per_cell": k_cell.tolist()}
    own = {}
    for key in ("ATLAS_regularised", "CMS"):
        own[key], n_full = own_coefficients(tab[key])
    files = sorted(glob.glob(os.path.join(DATA, "part_*.bin")))
    a = rows(files[:24])
    wa = {"none": np.ones(a.shape[0]), "ATLAS": angular(a, tab["ATLAS_regularised"], own["ATLAS_regularised"]), "CMS": angular(a, tab["CMS"], own["CMS"])}
    gb = tbin(a[:, 1].astype(np.float64), np.abs(a[:, 2].astype(np.float64)))
    print("PYTHIA's coefficients from %d full-phase-space events ; rows of the model %d ; angular weight (ATLAS) between %.3f and %.3f" % (
        n_full, a.shape[0], wa["ATLAS"].min(), wa["ATLAS"].max()))
    GG.setup()
    pool = pool_of(a)
    kp = kernel_pairs(pool, [74220901])
    d_os, d_ss = data_pairs("dimuon_pairs_v1"), data_pairs("dimuon_pairs_ss_v1")
    db_os, db_ss = tbin(d_os["pt"], d_os["absy"]), tbin(d_ss["pt"], d_ss["absy"])
    target = np.bincount(db_os, minlength=NPT * NY) - np.bincount(db_ss, weights=k_cell[d_ss["row"]], minlength=NPT * NY)
    var_t = np.bincount(db_os, minlength=NPT * NY) + np.bincount(db_ss, weights=k_cell[d_ss["row"]] ** 2, minlength=NPT * NY)
    print("data: opposite-sign %d, same-sign %d, signal %.0f" % (d_os["pt"].size, d_ss["pt"].size, target.sum()))

    weights = {"none": wa["none"], "ATLAS": wa["ATLAS"], "CMS": wa["CMS"]}
    rb = tbin(kp["pt"], kp["absy"])
    print("\n=== 1: closure in the pair pT and |y| (chi2 / bins) ===")
    res["closure"] = {}
    for name in ("none", "ATLAS", "CMS"):
        hm0 = np.bincount(rb, weights=wa[name][kp["idx"]], minlength=NPT * NY)
        t, hm = find_table(target, kp, wa[name], gb)
        weights[name + "+T"] = wa[name] * t[gb]
        res["closure"][name] = {"before": closure(target, hm0, var_t), "after": closure(target, hm, var_t), "T_min_max": [float(t[t != 1].min()), float(t[t != 1].max())]}
        print(" %-6s before: pT %.0f/%d  |y| %.0f/%d ; after three rounds: pT %.0f/%d  |y| %.0f/%d ; T between %.3f and %.3f" % (
            name, *res["closure"][name]["before"]["pair_pt"], *res["closure"][name]["before"]["abs_y"], *res["closure"][name]["after"]["pair_pt"],
            *res["closure"][name]["after"]["abs_y"], *res["closure"][name]["T_min_max"]))

    print("\n=== 2: R, both muons above 25 GeV, by ranges of the pair pT (data: opposite-sign pairs) ===")
    cut_d, cut_m = d_os["lo"] >= 25.0, kp["lo"] >= 25.0
    dr = [wmean(d_os["R"][cut_d & (d_os["pt"] >= lo) & (d_os["pt"] < hi)], np.ones(int((cut_d & (d_os["pt"] >= lo) & (d_os["pt"] < hi)).sum()))) for lo, hi in zip(QT[:-1], QT[1:])]
    print("   data          " + " ".join("%+.4f" % v[0] for v in dr) + " ; all pairs %+.5f" % d_os["R"][cut_d].mean())
    res["R"] = {"data": dr}
    for name in ("none", "ATLAS", "ATLAS+T", "CMS+T"):
        ww = weights[name][kp["idx"]]
        mr = [wmean(kp["R"][cut_m & (kp["pt"] >= lo) & (kp["pt"] < hi)], ww[cut_m & (kp["pt"] >= lo) & (kp["pt"] < hi)]) for lo, hi in zip(QT[:-1], QT[1:])]
        chi = float(sum((m_[0] - d_[0]) ** 2 / (m_[1] ** 2 + d_[1] ** 2) for m_, d_ in zip(mr, dr)))
        res["R"][name] = {"by_pair_pt": mr, "chi2_against_data": chi, "all_pairs": wmean(kp["R"][cut_m], ww[cut_m])[0]}
        print("   %-13s " % name + " ".join("%+.4f" % v[0] for v in mr) + " ; all pairs %+.5f ; chi2 against the data %.0f / 6" % (res["R"][name]["all_pairs"], chi))

    print("\n=== 3: softer muon pT, data's signal over model (ATLAS+T), normalised above 30 GeV ===")
    hd = np.histogram(d_os["lo"], bins=SOFT_E)[0] - np.histogram(d_ss["lo"], bins=SOFT_E, weights=k_cell[d_ss["row"]])[0]
    vd = np.histogram(d_os["lo"], bins=SOFT_E)[0] + np.histogram(d_ss["lo"], bins=SOFT_E, weights=k_cell[d_ss["row"]] ** 2)[0]
    ww = weights["ATLAS+T"][kp["idx"]]
    hm, vm = np.histogram(kp["lo"], bins=SOFT_E, weights=ww)[0], np.histogram(kp["lo"], bins=SOFT_E, weights=ww * ww)[0]
    top = SOFT_E[:-1] >= 30.0
    norm = hm[top].sum() / hd[top].sum()
    ratio, err = hd / hm * norm, np.sqrt(vd / hd ** 2 + vm / hm ** 2) * hd / hm * norm
    res["softer_muon_ratio"] = {"lower_edges": SOFT_E[:-1].tolist(), "ratio": ratio.tolist(), "error": err.tolist()}
    print("   lower edge: " + " ".join("%6.1f" % x for x in SOFT_E[:-1]))
    print("   ratio     : " + " ".join("%6.3f" % x for x in ratio))
    print("   error     : " + " ".join("%6.3f" % x for x in err))

    print("\n=== 4: shift against the full-simulation truth, in statistical errors: total (mean-mass rows, variance rows, Q rows) ===")
    cfg = np.load(os.path.join(DA.PARTS, "config_D.npz"), allow_pickle=True)
    used = cfg["used_Z"]
    proj = cfg["Ainv"] @ cfg["J"].T @ np.linalg.inv(cfg["C"])
    nz = 3 * int(used.sum())
    err_stat = np.sqrt(np.diag(cfg["V_stat"]))
    old = G3.load_pool_z(os.path.join(DA.PARTS, "pool_Z.npz"))
    st = {"old": G3.stats3("Z", DA.sums_of(old, [74220911], 16))[0]}
    keys = ("none", "ATLAS", "ATLAS+T", "CMS+T")
    for k in keys:
        st[k] = G3.stats3("Z", DA.sums_of(pool, [74220912], 2, weights=weights[k]))[0]
    stat_of_row = np.tile(np.arange(3), int(used.sum()))
    res["shift"] = {}
    print("%-9s | " % "par" + " | ".join("%-28s" % k for k in keys))
    for i, p in enumerate(DA.PARS):
        row = {}
        for k in keys:
            d = np.zeros(cfg["J"].shape[0])
            d[:nz] = (st[k] - st["old"])[used].reshape(-1)
            cc = -(proj[i, :nz] * d[:nz]) / err_stat[i]
            row[k] = [float(cc.sum()), float(cc[stat_of_row == 0].sum()), float(cc[stat_of_row == 1].sum()), float(cc[stat_of_row == 2].sum())]
        res["shift"][p] = row
        print("%-9s | " % p + " | ".join("%+6.1f (%+6.1f %+5.1f %+6.1f)" % tuple(row[k]) for k in keys))

    print("\n=== 5: known answer through the kernel (24 other files with a made-up distortion play the data) ===")
    b2 = rows(files[24:48])
    dist = lambda x: (1.0 + x[:, 1].astype(np.float64) / 50.0) ** -0.5 * (1.0 - 0.1 * np.abs(x[:, 2].astype(np.float64)))
    kb = kernel_pairs(pool_of(b2), [74220921])
    wb = dist(b2)[kb["idx"]]
    scale = target.sum() / wb.sum()
    tgt_k = np.bincount(tbin(kb["pt"], kb["absy"]), weights=wb * scale, minlength=NPT * NY)
    del b2
    tk, hmk = find_table(tgt_k, kp, np.ones(a.shape[0]), gb)
    w_found, w_true = tk[gb], dist(a)
    res["known_answer"] = {"closure_after": closure(tgt_k, hmk, np.clip(tgt_k, 1.0, None))}
    sums = {n: DA.sums_of(pool, [74220931], 2, weights=w) for n, w in (("found", w_found), ("true", w_true))}
    n_data = target.sum()
    worst = {"mean": 0.0, "variance": 0.0, "Q": 0.0}
    for cc in range(len(CELLS)):
        for cls in range(4):
            sel = np.arange(288).reshape(len(CELLS), 12, 4)[cc, :, cls]
            s = {n: v[sel].sum(axis=0) for n, v in sums.items()}
            if s["true"][9] < 200:
                continue
            n_exp = n_data * s["true"][0] / sums["true"][:, 0].sum()

            def mom(x):
                mu, m2, m3, m4, q1, q2 = (x[i] / x[0] for i in (1, 2, 3, 4, 5, 6))
                var = m2 - mu * mu
                return mu, var, m4 - 4 * mu * m3 + 6 * mu * mu * m2 - 3 * mu ** 4, q1, q2 - q1 * q1
            f_, t_ = mom(s["found"]), mom(s["true"])
            d_mean = (f_[0] - t_[0]) / np.sqrt(t_[1] / n_exp)
            d_var = (f_[1] - t_[1]) / np.sqrt((t_[2] - t_[1] ** 2) / n_exp)
            d_q = (f_[3] - t_[3]) / np.sqrt(t_[4] / n_exp)
            worst = {"mean": max(worst["mean"], abs(d_mean)), "variance": max(worst["variance"], abs(d_var)), "Q": max(worst["Q"], abs(d_q))}
    res["known_answer"].update({"largest_in_data_errors": worst, "line": LINE, "pass": bool(max(worst.values()) <= LINE)})
    print(" closure after: pT %.0f/%d  |y| %.0f/%d ; largest difference to the truth over cells and classes, in the data's errors: mean %.2f, variance %.2f, Q %.2f ; line %.2f" % (
        *res["known_answer"]["closure_after"]["pair_pt"], *res["known_answer"]["closure_after"]["abs_y"], worst["mean"], worst["variance"], worst["Q"], LINE))
    np.savez(os.path.join(HERE, "z_weight_recipe.npz"), own_ATLAS=own["ATLAS_regularised"], own_CMS=own["CMS"], T_ATLAS=find_table(target, kp, wa["ATLAS"], gb)[0],
             pt_edges=PT_E, y_edges=Y_E, k_same_sign_per_cell=k_cell)
    with open(os.path.join(HERE, "z_weights.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
