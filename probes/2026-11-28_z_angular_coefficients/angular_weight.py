# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): the Z sample of PYTHIA 8 alone, weighted so that its decay
angles follow the angular coefficients MEASURED at 8 TeV (Ziqing, 2026-11-28: option 3).

Angles: Collins-Soper frame of the muon pair BEFORE radiation; theta and phi of the negative muon; z along the
pair's pz; x in the plane of the two beams, on the side of the pair's transverse momentum.
    f(theta, phi; A) = (1 + c^2) + A0/2 (1 - 3 c^2) + A1 sin2theta cos(phi) + A2/2 sin^2(theta) cos(2 phi)
                       + A3 sin(theta) cos(phi) + A4 c + A5 sin^2(theta) sin(2 phi) + A6 sin2theta sin(phi)
                       + A7 sin(theta) sin(phi)
PYTHIA's own coefficients are taken from the sample by moments in the full phase space, in the measurement's
bins of the boson pT and |y| (boson mass 81 to 101 GeV).  Weight of an event:
    w = f(angles; measured coefficients of its bin) / f(angles; PYTHIA's coefficients of its bin).
It depends on the boson's pT and rapidity and the two angles before radiation; the mass is not in it.  Events
beyond the measured |y| keep weight 1.

Weight sets:  "CMS" (A0 to A4 from arXiv:1504.03512, muon pairs, |y| < 2.1; the rest PYTHIA's own),
              "ATLAS" (A0 to A7 from arXiv:1606.00689, regularised, |y| < 2),
              "CMS_A0_A1_A2" (only the three that do not know the charge; A3, A4 PYTHIA's own).

Readings.
 1  known answers: cos(theta) from the explicit boost against the closed formula; the weighted sample's moments
    give back the target coefficients.
 2  PYTHIA's coefficients beside the measured ones.
 3  after the kernel: R = (pT_f - pT_b)/(pT_f + pT_b) (both muons above 25 GeV) beside the data's and the old
    pool's (r_on_data.json).
 4  the shifts of the twelve parameters against the old pool, split by statistic (as d_shift_anatomy4.py).

Written before looking (2026-11-28, 05:07):
 C1  PYTHIA's A1 is above the CMS A1 in the bins from 20 to 120 GeV of both |y| bins, by a factor between 1.3
     and 3.  Probability 0.6.
 C2  with the CMS weights R (both muons above 25 GeV, all pairs) falls from about 0.0106 to between 0.0035 and
     0.0060 (data 0.0047, old pool 0.0037).  Probability 0.6.
 C3  the ATLAS weights give R within 0.001 of the CMS weights.  Probability 0.6.
 C4  with either weight the part of the shift of a (barrel) that comes through the Q rows is below 2
     statistical errors in absolute value (it is -8 without).  Probability 0.5.
 C5  the shift of d differs by more than 3 statistical errors between "CMS" and "CMS_A0_A1_A2" in at least one
     group: the coefficients that know the charge matter for d.  Probability 0.5.

usage: python -B angular_weight.py     (GPU)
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
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-28_z_truth_sample"))
import g3fit3 as G3  # noqa: E402
import g3fit3_gpu as GG  # noqa: E402
import d_shift_anatomy as A  # noqa: E402

DATA = "D:/otus_program_data/probe_z_angular_2026-11-28"
MMU = 0.1056583745
NAMES = ["A%d" % i for i in range(8)]
QT = np.array([0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 1e9])


def p4(pt, eta, phi):
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    return np.sqrt(px * px + py * py + pz * pz + MMU * MMU), np.stack([px, py, pz])


def cs_angles(ptm, etam, phim, ptp, etap, phip):
    """cos(theta), phi of the negative muon in the Collins-Soper frame, by an explicit boost; and cos(theta) from
    the closed formula, for the known answer."""
    em, pm = p4(ptm, etam, phim)
    ep, pp = p4(ptp, etap, phip)
    E, P = em + ep, pm + pp
    m2 = E * E - (P * P).sum(axis=0)
    s = np.where(P[2] >= 0, 1.0, -1.0)
    b = P / E
    b2 = (b * b).sum(axis=0)
    g = 1.0 / np.sqrt(1.0 - b2)
    g2 = np.where(b2 > 0, (g - 1.0) / np.where(b2 > 0, b2, 1.0), 0.0)

    def boost(e, p):
        bp = (b * p).sum(axis=0)
        return p + (g2 * bp - g * e) * b

    unit = lambda v: v / np.sqrt((v * v).sum(axis=0))
    zero, one = np.zeros_like(s), np.ones_like(s)
    a1, a2 = unit(boost(one, np.stack([zero, zero, s]))), unit(boost(one, np.stack([zero, zero, -s])))
    l = unit(boost(em, pm))
    z, x = unit(a1 - a2), unit(-(a1 + a2))
    y = np.cross(z, x, axis=0)
    c = (l * z).sum(axis=0)
    phi = np.arctan2((l * y).sum(axis=0), (l * x).sum(axis=0))
    qt2 = P[0] ** 2 + P[1] ** 2
    lmp, lmm, lpp, lpm = (em + pm[2]), (em - pm[2]), (ep + pp[2]), (ep - pp[2])
    c_formula = (lmp * lpm - lmm * lpp) / np.sqrt(m2 * (m2 + qt2)) * s
    return c, phi, c_formula


def harmonics(c, phi):
    """The eight angular functions that multiply A0 .. A7 in f (without the 1 + c^2), shape (8, n)."""
    st = np.sqrt(np.clip(1.0 - c * c, 0.0, None))
    s2t = 2.0 * st * c
    return np.stack([0.5 * (1.0 - 3.0 * c * c), s2t * np.cos(phi), 0.5 * st * st * np.cos(2 * phi), st * np.cos(phi), c,
                     st * st * np.sin(2 * phi), s2t * np.sin(phi), st * np.sin(phi)])


def moments(c, phi, w):
    """A0 .. A7 from the weighted moments, with errors."""
    st = np.sqrt(np.clip(1.0 - c * c, 0.0, None))
    s2t = 2.0 * st * c
    terms = [4.0 - 10.0 * c * c, 5.0 * s2t * np.cos(phi), 10.0 * st * st * np.cos(2 * phi), 4.0 * st * np.cos(phi), 4.0 * c,
             5.0 * st * st * np.sin(2 * phi), 5.0 * s2t * np.sin(phi), 4.0 * st * np.sin(phi)]
    sw = w.sum()
    val = np.array([(w * t).sum() / sw for t in terms])
    err = np.array([np.sqrt((w * w * (t - v) ** 2).sum()) / sw for t, v in zip(terms, val)])
    return val, err


def binning(src, pt, absy):
    e = np.asarray(src["pt_edges"], dtype=np.float64)
    ip = np.clip(np.searchsorted(e, pt, side="right") - 1, 0, len(e) - 2)
    iy = np.full(pt.size, -1)
    for j, (lo, hi) in enumerate(src["y_bins"]):
        iy[(absy >= lo) & (absy < hi)] = j
    return ip, iy, len(e) - 1, len(src["y_bins"])


def model_r(pool, seed):
    """Selected pairs after the kernel: pair index in the pool, R, pair pT, softer muon pT."""
    P = GG.pool_to_device(pool)
    m = GG.make_model("Z", P, np.arange(pool["n"]), seed, n_rep=1, weights=np.arange(pool["n"], dtype=np.float64))
    par = GG.G.par4(None)
    out = {k: [] for k in ("idx", "R", "qt", "lo")}
    with torch.no_grad():
        for ch in m["chunks"]:
            n = ch["n"]
            b, mass, p1, p2 = GG.chunk_entries("Z", ch, par)
            e1, e2 = ch["eta_r"][:n].to(torch.float64), ch["eta_r"][n:].to(torch.float64)
            sel = (b >= 0) & (mass >= 81.0) & (mass < 101.0)
            pz = p1 * torch.sinh(e1) + p2 * torch.sinh(e2)
            qt = torch.sqrt(torch.clamp(p1 * p1 + p2 * p2 + 2.0 * p1 * p2 * ch["cdphi"], min=0.0))
            r = torch.where((e1 - e2) * torch.sign(pz) > 0, p1 - p2, p2 - p1) / (p1 + p2)
            for k, v in (("idx", ch["w"]), ("R", r), ("qt", qt), ("lo", torch.minimum(p1, p2))):
                out[k].append(v[sel].cpu().numpy())
    GG.free(m)
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["idx"] = np.rint(out["idx"]).astype(np.int64)
    return out


def wmean(x, w):
    sw = w.sum()
    mu = (w * x).sum() / sw
    return float(mu), float(np.sqrt((w * w * (x - mu) ** 2).sum()) / sw)


def main():
    with open(os.path.join(HERE, "coefficients.json"), encoding="utf-8") as f:
        tab = json.load(f)
    files = sorted(glob.glob(os.path.join(DATA, "full_*.bin")))
    assert len(files) == 16, len(files)
    a = np.concatenate([np.fromfile(p, dtype=np.float32).reshape(-1, 22) for p in files])
    n = a.shape[0]
    col = lambda i: a[:, i].astype(np.float64)
    c, phi, c_formula = cs_angles(col(16), col(17), col(18), col(19), col(20), col(21))
    res = {"events": int(n), "known_answer_cos_theta_largest_difference": float(np.max(np.abs(c - c_formula)))}
    print("events %d ; cos(theta), boost against formula: largest difference %.1e" % (n, res["known_answer_cos_theta_largest_difference"]))
    ptb, absyb, mb = col(14), np.abs(col(15)), col(11)
    inwin = (mb >= 81.0) & (mb < 101.0)
    H = harmonics(c, phi)
    base = 1.0 + c * c

    # ---- PYTHIA's coefficients in the bins of each measurement, the weights, and the closure
    weights, res["tables"] = {}, {}
    for label, key, use in (("CMS", "CMS", range(5)), ("ATLAS", "ATLAS_regularised", range(8)), ("CMS_A0_A1_A2", "CMS", range(3))):
        src = tab[key]
        ip, iy, npt, ny = binning(src, ptb, absyb)
        w = np.ones(n)
        rows = []
        for j in range(ny):
            for k in range(npt):
                m = (iy == j) & (ip == k)
                mw = m & inwin
                if mw.sum() < 2000:
                    continue
                own, own_err = moments(c[mw], phi[mw], np.ones(int(mw.sum())))
                tgt = own.copy()
                for i in use:
                    tgt[i] = src[NAMES[i]]["value"][j][k]
                f_t = base[m] + (tgt[:, None] * H[:, m]).sum(axis=0)
                f_o = base[m] + (own[:, None] * H[:, m]).sum(axis=0)
                w[m] = np.clip(f_t / np.clip(f_o, 1e-3, None), 0.2, 5.0)
                back, back_err = moments(c[mw], phi[mw], w[mw])
                rows.append({"y_bin": src["y_bins"][j], "pt_bin": [src["pt_edges"][k], src["pt_edges"][k + 1]], "events": int(mw.sum()),
                             "pythia": own.tolist(), "pythia_error": own_err.tolist(), "target": tgt.tolist(),
                             "measured_error": [src[NAMES[i]]["error"][j][k] if NAMES[i] in src else None for i in range(8)],
                             "after_weighting": back.tolist(), "closure_in_errors": float(np.max(np.abs(back - tgt) / back_err))})
        weights[label] = w
        res["tables"][label] = rows
        print("\n=== %s: weight between %.3f and %.3f ; at the clip: %d ; largest closure deviation %.1f errors ; events beyond the measured |y|: %.4f ===" % (
            label, w.min(), w.max(), int(((w <= 0.2) | (w >= 5.0)).sum()), max(r["closure_in_errors"] for r in rows), float((iy < 0).mean())))
        if label != "CMS_A0_A1_A2":
            print("  |y| bin, pT bin        " + "   ".join("%s: PYTHIA / measured" % NAMES[i] for i in (0, 1, 2, 3, 4)))
            for r in rows:
                if label == "ATLAS" and int(np.searchsorted(src["pt_edges"], r["pt_bin"][0])) % 3 != 0:
                    continue
                print("  %g-%g  %5g-%-6g " % (*r["y_bin"], *r["pt_bin"]) + "   ".join("%+.3f / %+.3f±%.3f" % (r["pythia"][i], r["target"][i], r["measured_error"][i]) for i in (0, 1, 2, 3, 4)))

    # ---- acceptance, kernel, R
    keep = (a[:, 3] > 3.5) & (a[:, 7] > 3.5) & (np.abs(a[:, 4]) < 2.4) & (np.abs(a[:, 8]) < 2.4)
    ak = a[keep]
    cat = lambda i, j: np.concatenate([ak[:, i], ak[:, j]])
    pool = {"n": int(ak.shape[0]), "q": cat(6, 10).astype(np.int8), "pt": cat(3, 7).astype(np.float32), "gpt": cat(3, 7).astype(np.float64),
            "eta": cat(4, 8).astype(np.float32), "phi": cat(5, 9).astype(np.float32)}       # v3 files: columns 6, 10 are the charges
    wk = {"none": np.ones(pool["n"])}
    wk.update({k: v[keep] for k, v in weights.items()})
    del a, ak
    GG.setup()
    mr = model_r(pool, [74310001])
    with open(os.path.join(ROOT, "probes", "2026-11-28_z_truth_sample", "r_on_data.json"), encoding="utf-8") as f:
        ref = json.load(f)["cuts"]["softer_muon_above_25"]
    cut = mr["lo"] >= 25.0
    res["R_both_muons_above_25"] = {"data": ref["all"]["data"][:2], "old_pool": ref["all"]["old"][:2], "by_pair_pt": {}}
    print("\n=== R after the kernel, both muons above 25 GeV ===")
    print("   data %+.5f ± %.5f ; old pool %+.5f ± %.5f" % (*ref["all"]["data"][:2], *ref["all"]["old"][:2]))
    for k, w in wk.items():
        ww = w[mr["idx"]]
        allp = wmean(mr["R"][cut], ww[cut])
        chi_d = chi_o = 0.0
        rows = []
        for row in ref["by_pair_pt"]:
            lo, hi = row["range"]
            m = cut & (mr["qt"] >= lo) & (mr["qt"] < hi)
            v = wmean(mr["R"][m], ww[m])
            rows.append(v)
            chi_d += (v[0] - row["data"][0]) ** 2 / (v[1] ** 2 + row["data"][1] ** 2)
            chi_o += (v[0] - row["old"][0]) ** 2 / (v[1] ** 2 + row["old"][1] ** 2)
        res["R_both_muons_above_25"][k] = {"all_pairs": list(allp), "by_pair_pt": rows, "chi2_against_data_6_bins": chi_d, "chi2_against_old_pool_6_bins": chi_o}
        print("   %-13s all pairs %+.5f ± %.5f ; by pair pT: %s ; chi2 against the data %.0f / 6, against the old pool %.0f / 6" % (
            k, *allp, " ".join("%+.4f" % v[0] for v in rows), chi_d, chi_o))
    print("   data by pair pT:     " + " ".join("%+.4f" % r["data"][0] for r in ref["by_pair_pt"]))
    print("   old pool by pair pT: " + " ".join("%+.4f" % r["old"][0] for r in ref["by_pair_pt"]))

    # ---- the shifts of the parameters against the old pool
    cfg = np.load(os.path.join(A.PARTS, "config_D.npz"), allow_pickle=True)
    used = cfg["used_Z"]
    proj = cfg["Ainv"] @ cfg["J"].T @ np.linalg.inv(cfg["C"])
    nz = 3 * int(used.sum())
    err_stat = np.sqrt(np.diag(cfg["V_stat"]))
    old = G3.load_pool_z(os.path.join(A.PARTS, "pool_Z.npz"))
    st = {"old": G3.stats3("Z", A.sums_of(old, [74310011], 16))[0]}
    for k, w in wk.items():
        st[k] = G3.stats3("Z", A.sums_of(pool, [74310012], 2, weights=w))[0]
    bins = np.nonzero(used)[0]
    stat_of_row = np.tile(np.arange(3), bins.size)
    res["shift_in_statistical_errors"] = {}
    keys = list(wk)
    print("\n=== shift against the old pool, in statistical errors: total (mean-mass rows, variance rows, Q rows) ===")
    print("%-9s | " % "par" + " | ".join("%-28s" % k for k in keys))
    for i, p in enumerate(A.PARS):
        row = {}
        for k in keys:
            d = np.zeros(cfg["J"].shape[0])
            d[:nz] = (st[k] - st["old"])[used].reshape(-1)
            cc = -(proj[i, :nz] * d[:nz]) / err_stat[i]
            row[k] = {"total": float(cc.sum()), "mean mass": float(cc[stat_of_row == 0].sum()), "variance": float(cc[stat_of_row == 1].sum()), "Q": float(cc[stat_of_row == 2].sum())}
        res["shift_in_statistical_errors"][p] = row
        print("%-9s | " % p + " | ".join("%+6.1f (%+6.1f %+5.1f %+6.1f)" % (row[k]["total"], row[k]["mean mass"], row[k]["variance"], row[k]["Q"]) for k in keys))
    with open(os.path.join(HERE, "angular_weight.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
