# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): the Z weights, second version.

z_weights.py found two things to mend.
 (i)  The softer muon's pT: between 8 and 25 GeV the data's signal is 5 to 20% below the model (nothing below
      8 GeV: the trigger).  The J/psi rule has a table in the two muon pT for this; the Z gets one too.
 (ii) Known answer: the charge statistic of some (cell, class) was 0.50 of the data's error off (line 0.32).  The
      table in the pair pT was a step function with wide bins at high pT.

    w = A  x  T(pair pT, |y|)  x  U[softer muon pT, harder muon pT]
 A  as in z_weights.py (ATLAS coefficients; CMS as the cross-check).
 T  now interpolated in ln(1 + pair pT) between the bins' mean pT, one curve per |y| bin.
 U  data over model in bins of the two muon pT (after the kernel), applied by the generator-level bin.
T and U are found by turns (as T1 and T2 of the J/psi), six rounds.

Known answer through the kernel: 24 other files with a made-up distortion in the pair pT and |y|,
(1 + pT/50)^-0.5 x (1 - 0.1 |y|), times a made-up efficiency of the softer muon, 0 below 8 GeV and rising from 0.8
at 8 GeV to 1 at 30 GeV, play the data.  Per cell and class: mean mass, variance, charge statistic of the model
with the found tables against the model with the truth applied row by row, in the data's statistical errors.
Line 0.32.

Written before looking (2026-11-28, 06:42):
 U1  the two tables settle (last move below 1e-3) and close the pair pT, |y| and both muon pT (chi2 per bin
     below 2).  Probability 0.6.
 U2  known answer: mean, variance and charge statistic all within 0.32.  Probability 0.5.
 U3  data: U along the softer muon (harder muon above 30 GeV) rises from about 0.8 at 8 to 10 GeV to within 2%
     of 1 above 25 GeV.  Probability 0.7.
 U4  the shift of a against the full-simulation truth is the same in the two groups within 3 statistical
     errors.  Probability 0.5.

FIRST RUN (06:37; *_broken_normalisation.*): not usable.  The step for U divided every bin, also those without
data, by a normalisation in every round, and the two steps did not carry the totals; the tables ran away (U up
to 102).  A mistake in the program.  fit() is now plain iterative proportional fitting.  The predictions above
stand for the second run.

usage: python -B z_weights_v2.py     (GPU)
"""
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import z_weights as Z1  # noqa: E402

GG, G3, DA, grid, ROOT = Z1.GG, Z1.G3, Z1.DA, Z1.grid, Z1.ROOT
CELLS, PT_E, Y_E, NPT, NY, QT, LINE = Z1.CELLS, Z1.PT_E, Z1.Y_E, Z1.NPT, Z1.NY, Z1.QT, Z1.LINE
LO_E = np.array([3.5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 25, 30, 35, 40, 50, 1e9], dtype=np.float64)
HI_E = np.array([3.5, 20, 25, 30, 35, 40, 45, 50, 60, 80, 1e9], dtype=np.float64)
NLO, NHI = len(LO_E) - 1, len(HI_E) - 1


def ubin(lo, hi):
    return np.clip(np.searchsorted(LO_E, lo, side="right") - 1, 0, NLO - 1) * NHI + np.clip(np.searchsorted(HI_E, hi, side="right") - 1, 0, NHI - 1)


def kernel_pairs(pool, seed):
    P = GG.pool_to_device(pool)
    m = GG.make_model("Z", P, np.arange(pool["n"]), seed, n_rep=1, weights=np.arange(pool["n"], dtype=np.float64))
    par = GG.G.par4(None)
    out = {k: [] for k in ("idx", "pt", "absy", "R", "lo", "hi")}
    with torch.no_grad():
        for ch in m["chunks"]:
            n = ch["n"]
            b, mass, p1, p2 = GG.chunk_entries("Z", ch, par)
            e1, e2 = ch["eta_r"][:n].to(torch.float64), ch["eta_r"][n:].to(torch.float64)
            sel = (b >= 0) & (mass >= 81.0) & (mass < 101.0)
            pz, en = p1 * torch.sinh(e1) + p2 * torch.sinh(e2), p1 * torch.cosh(e1) + p2 * torch.cosh(e2)
            qt = torch.sqrt(torch.clamp(p1 * p1 + p2 * p2 + 2.0 * p1 * p2 * ch["cdphi"], min=0.0))
            r = torch.where((e1 - e2) * torch.sign(pz) > 0, p1 - p2, p2 - p1) / (p1 + p2)
            for k, v in (("idx", ch["w"]), ("pt", qt), ("absy", (0.5 * torch.log((en + pz) / (en - pz))).abs()), ("R", r),
                         ("lo", torch.minimum(p1, p2)), ("hi", torch.maximum(p1, p2))):
                out[k].append(v[sel].cpu().numpy())
    GG.free(m)
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["idx"] = np.rint(out["idx"]).astype(np.int64)
    return out


def data_pairs(folder):
    out = {k: [] for k in ("row", "pt", "absy", "R", "lo", "hi")}
    for p in sorted(glob.glob(os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", folder, "part-*.npz"))):
        with np.load(p) as d:
            k = (d["m"] >= 81.0) & (d["m"] < 101.0) & (d["nMuon"] == 2)
            p1, e1, p2, e2 = (d[x][k].astype(np.float64) for x in ("pt1", "eta1", "pt2", "eta2"))
            qt, y = d["pt"][k].astype(np.float64), d["y"][k].astype(np.float64)
        cell = np.asarray(grid.assign(p1, e1, p2, e2)["cell"])
        ok = np.isin(cell, CELLS)
        first = (e1 - e2) * np.sign(y) > 0
        for key, v in (("row", np.searchsorted(CELLS, cell)), ("pt", qt), ("absy", np.abs(y)), ("R", np.where(first, p1 - p2, p2 - p1) / (p1 + p2)),
                       ("lo", np.minimum(p1, p2)), ("hi", np.maximum(p1, p2))):
            out[key].append(v[ok])
    return {k: np.concatenate(v) for k, v in out.items()}


class Tables:
    """T (interpolated in the pair pT, per |y| bin) and U (bins of the two muon pT), found by turns."""

    def __init__(self, gen, kp, w_rows):
        self.gen, self.kp, self.w = gen, kp, w_rows
        self.gy = np.clip(np.searchsorted(Y_E, gen["absy"], side="right") - 1, 0, NY - 1)
        self.gx = np.log1p(gen["pt"])
        self.gu = ubin(gen["lo"], gen["hi"])
        self.rt, self.ru = Z1.tbin(kp["pt"], kp["absy"]), ubin(kp["lo"], kp["hi"])
        self.t, self.u = np.ones((NPT, NY)), np.ones(NLO * NHI)
        base = w_rows[kp["idx"]]
        sw = np.bincount(self.rt, weights=base, minlength=NPT * NY)
        sx = np.bincount(self.rt, weights=base * np.log1p(kp["pt"]), minlength=NPT * NY)
        mid = np.log1p(np.sqrt(np.clip(PT_E[:-1], 0.5, None) * np.minimum(PT_E[1:], 300.0)))
        self.xc = np.where(sw > 0, sx / np.where(sw > 0, sw, 1.0), np.repeat(mid, NY)).reshape(NPT, NY)

    def t_rows(self):
        out = np.ones(self.gx.size)
        for j in range(NY):
            m = self.gy == j
            out[m] = np.interp(self.gx[m], self.xc[:, j], self.t[:, j])
        return out

    def rows(self):
        return self.w * self.t_rows() * self.u[self.gu]

    def fit(self, tgt_t, tgt_u, rounds=10):
        """Iterative proportional fitting: each step makes the model's histogram equal the target's in one of the
        two tables, totals included (the two targets are the same pairs, so they have the same total).  No other
        normalisation.  A bin of U where the data have nothing gets zero."""
        move = np.inf
        for _ in range(rounds):
            wr = self.rows()[self.kp["idx"]]
            hm = np.bincount(self.rt, weights=wr, minlength=NPT * NY)
            ok = (tgt_t > 50.0) & (hm > 0)
            r = np.where(ok, tgt_t / np.where(ok, hm, 1.0), 1.0)
            self.t = self.t * r.reshape(NPT, NY)
            wr = self.rows()[self.kp["idx"]]
            hu = np.bincount(self.ru, weights=wr, minlength=NLO * NHI)
            has = hu > 0
            ru = np.where(has, np.clip(tgt_u, 0.0, None) / np.where(has, hu, 1.0), 1.0)
            self.u = self.u * ru
            big = has & (tgt_u > 50.0)
            move = max(np.max(np.abs(np.log(r[ok]))), np.max(np.abs(np.log(ru[big]))))
        return float(move)

    def closure(self, tgt_t, var_t, tgt_u, var_u):
        wr = self.rows()[self.kp["idx"]]
        hm, hu = np.bincount(self.rt, weights=wr, minlength=NPT * NY), np.bincount(self.ru, weights=wr, minlength=NLO * NHI)
        out = {}
        for name, a, b_, v, shape, ax in (("pair_pt", tgt_t, hm, var_t, (NPT, NY), 1), ("abs_y", tgt_t, hm, var_t, (NPT, NY), 0),
                                         ("softer_muon_pt", tgt_u, hu, var_u, (NLO, NHI), 1), ("harder_muon_pt", tgt_u, hu, var_u, (NLO, NHI), 0)):
            s = a.sum() / b_.sum()
            x, y, vv = a.reshape(shape).sum(axis=ax), b_.reshape(shape).sum(axis=ax) * s, v.reshape(shape).sum(axis=ax)
            use = x > 50.0
            out[name] = [float(np.sum((x - y)[use] ** 2 / np.clip(vv[use], 1.0, None))), int(use.sum())]
        return out


def gen_of(a):
    f = lambda i: a[:, i].astype(np.float64)
    return {"pt": f(1), "absy": np.abs(f(2)), "lo": np.minimum(f(3), f(7)), "hi": np.maximum(f(3), f(7))}


def main():
    with open(os.path.join(ROOT, "probes", "2026-11-28_z_angular_coefficients", "coefficients.json"), encoding="utf-8") as f:
        tab = json.load(f)
    with open(os.path.join(ROOT, "probes", "2026-11-28_background_unified", "ss_template.json"), encoding="utf-8") as f:
        sst = json.load(f)["data"]["Z"]
    k_cell = np.array([sst[str(c)]["share_k_linear"] / sst[str(c)]["SS_over_OS"] for c in CELLS])
    rec = np.load(os.path.join(HERE, "z_weight_recipe.npz"))
    files = sorted(glob.glob(os.path.join(Z1.DATA, "part_*.bin")))
    a = Z1.rows(files[:24])
    wa = {"ATLAS": Z1.angular(a, tab["ATLAS_regularised"], rec["own_ATLAS"]), "CMS": Z1.angular(a, tab["CMS"], rec["own_CMS"])}
    gen = gen_of(a)
    GG.setup()
    pool = Z1.pool_of(a)
    kp = kernel_pairs(pool, [74230901])
    d_os, d_ss = data_pairs("dimuon_pairs_v1"), data_pairs("dimuon_pairs_ss_v1")
    kss = k_cell[d_ss["row"]]
    hist = lambda idx, n, w=None: np.bincount(idx, weights=w, minlength=n).astype(np.float64)
    tgt_t = hist(Z1.tbin(d_os["pt"], d_os["absy"]), NPT * NY) - hist(Z1.tbin(d_ss["pt"], d_ss["absy"]), NPT * NY, kss)
    var_t = hist(Z1.tbin(d_os["pt"], d_os["absy"]), NPT * NY) + hist(Z1.tbin(d_ss["pt"], d_ss["absy"]), NPT * NY, kss ** 2)
    tgt_u = hist(ubin(d_os["lo"], d_os["hi"]), NLO * NHI) - hist(ubin(d_ss["lo"], d_ss["hi"]), NLO * NHI, kss)
    var_u = hist(ubin(d_os["lo"], d_os["hi"]), NLO * NHI) + hist(ubin(d_ss["lo"], d_ss["hi"]), NLO * NHI, kss ** 2)
    res, weights = {}, {}
    print("=== the data ===")
    for name in ("ATLAS", "CMS"):
        tb = Tables(gen, kp, wa[name])
        move = tb.fit(tgt_t, tgt_u)
        weights[name + "+T+U"] = tb.rows()
        cl = tb.closure(tgt_t, var_t, tgt_u, var_u)
        res[name] = {"last_move": move, "closure": cl, "T_min_max": [float(tb.t.min()), float(tb.t.max())]}
        print(" %-5s last move %.1e ; closure chi2/bins: " % (name, move) + "  ".join("%s %.0f/%d" % (k, *v) for k, v in cl.items()) + " ; T between %.3f and %.3f" % (tb.t.min(), tb.t.max()))
        if name == "ATLAS":
            u = tb.u.reshape(NLO, NHI)
            col = int(np.searchsorted(HI_E, 31.0) - 1)
            res["U_along_softer_muon_harder_30_to_35"] = {"lower_edges": LO_E[:-1].tolist(), "U": u[:, col].tolist()}
            print("   U along the softer muon (harder muon 30 to 35 GeV), by lower edge: " + " ".join("%g:%.3f" % (e, x) for e, x in zip(LO_E[:-1], u[:, col])))
            np.savez(os.path.join(HERE, "z_weight_recipe_v2.npz"), own_ATLAS=rec["own_ATLAS"], T=tb.t, T_x=tb.xc, U=tb.u, pt_edges=PT_E, y_edges=Y_E, lo_edges=LO_E, hi_edges=HI_E,
                     k_same_sign_per_cell=k_cell)

    print("=== R, both muons above 25 GeV, by ranges of the pair pT ===")
    cut_d, cut_m = d_os["lo"] >= 25.0, kp["lo"] >= 25.0
    rng_ = list(zip(QT[:-1], QT[1:]))
    dr = [Z1.wmean(d_os["R"][cut_d & (d_os["pt"] >= lo) & (d_os["pt"] < hi)], np.ones(int((cut_d & (d_os["pt"] >= lo) & (d_os["pt"] < hi)).sum()))) for lo, hi in rng_]
    print("   data          " + " ".join("%+.4f" % v[0] for v in dr))
    res["R"] = {"data": dr}
    for name in ("ATLAS+T+U", "CMS+T+U"):
        ww = weights[name][kp["idx"]]
        mr = [Z1.wmean(kp["R"][cut_m & (kp["pt"] >= lo) & (kp["pt"] < hi)], ww[cut_m & (kp["pt"] >= lo) & (kp["pt"] < hi)]) for lo, hi in rng_]
        chi = float(sum((m_[0] - d_[0]) ** 2 / (m_[1] ** 2 + d_[1] ** 2) for m_, d_ in zip(mr, dr)))
        res["R"][name] = {"by_pair_pt": mr, "chi2_against_data": chi}
        print("   %-13s " % name + " ".join("%+.4f" % v[0] for v in mr) + " ; chi2 against the data %.0f / 6" % chi)

    print("=== shift against the full-simulation truth, in statistical errors: total (mean-mass rows, variance rows, Q rows) ===")
    cfg = np.load(os.path.join(DA.PARTS, "config_D.npz"), allow_pickle=True)
    used = cfg["used_Z"]
    proj = cfg["Ainv"] @ cfg["J"].T @ np.linalg.inv(cfg["C"])
    nz = 3 * int(used.sum())
    err_stat = np.sqrt(np.diag(cfg["V_stat"]))
    old = G3.load_pool_z(os.path.join(DA.PARTS, "pool_Z.npz"))
    st = {"old": G3.stats3("Z", DA.sums_of(old, [74230911], 16))[0]}
    keys = ("ATLAS+T+U", "CMS+T+U")
    for k in keys:
        st[k] = G3.stats3("Z", DA.sums_of(pool, [74230912], 2, weights=weights[k]))[0]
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

    print("=== known answer through the kernel ===")
    b2 = Z1.rows(files[24:48])

    def truth(x):
        g = gen_of(x)
        eff = np.where(g["lo"] >= 8.0, 0.8 + 0.2 * np.clip((g["lo"] - 8.0) / 22.0, 0.0, 1.0), 0.0)
        return (1.0 + g["pt"] / 50.0) ** -0.5 * (1.0 - 0.1 * g["absy"]) * eff
    kb = kernel_pairs(Z1.pool_of(b2), [74230921])
    wb = truth(b2)[kb["idx"]]
    wb = wb * (tgt_t.sum() / wb.sum())
    del b2
    kt = hist(Z1.tbin(kb["pt"], kb["absy"]), NPT * NY, wb)
    ku = hist(ubin(kb["lo"], kb["hi"]), NLO * NHI, wb)
    tk = Tables(gen, kp, np.ones(gen["pt"].size))
    move = tk.fit(kt, ku)
    cl = tk.closure(kt, np.clip(kt, 1.0, None), ku, np.clip(ku, 1.0, None))
    sums = {n: DA.sums_of(pool, [74230931], 2, weights=w) for n, w in (("found", tk.rows()), ("true", truth(a)))}
    n_data, worst, where = tgt_t.sum(), {"mean": 0.0, "variance": 0.0, "Q": 0.0}, {}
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
            d = {"mean": (f_[0] - t_[0]) / np.sqrt(t_[1] / n_exp), "variance": (f_[1] - t_[1]) / np.sqrt((t_[2] - t_[1] ** 2) / n_exp), "Q": (f_[3] - t_[3]) / np.sqrt(t_[4] / n_exp)}
            for k, v in d.items():
                if abs(v) > worst[k]:
                    worst[k], where[k] = abs(v), "cell %d class %d (%.0f expected pairs)" % (CELLS[cc], cls, n_exp)
    res["known_answer"] = {"last_move": move, "closure": cl, "largest_in_data_errors": worst, "where": where, "line": LINE, "pass": bool(max(worst.values()) <= LINE)}
    print(" last move %.1e ; closure: " % move + "  ".join("%s %.0f/%d" % (k, *v) for k, v in cl.items()))
    print(" largest difference to the truth, in the data's errors: " + " ; ".join("%s %.2f at %s" % (k, worst[k], where.get(k, "-")) for k in worst) + " ; line %.2f" % LINE)
    with open(os.path.join(HERE, "z_weights_v2.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
