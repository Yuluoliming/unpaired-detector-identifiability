# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): the Z weights, third version.

Decision of Ziqing, 2026-11-28: the pT boundary of the Z is 30 GeV, with 25 GeV as the cross-check.  One boundary
for two things: the table U is free only where the softer muon is below it and is 1 above; the high class of the
charge statistic is the softer muon at or above it.  The second version (all bins of U free) absorbed about 10% of
a scale difference between the data and the kernel (z_u_absorption_check.py) and is withdrawn.

    w = A  x  T(pair pT, |y|)  x  U[softer muon pT, harder muon pT]
 A  ATLAS coefficients over PYTHIA's own (CMS as the cross-check), as before.
 T  interpolated in ln(1 + pair pT) as before and NOW ALSO in |y| (straight lines between the |y| bins' means).
    Reason to try it: the charge statistic of one class (plus muon in the barrel, minus in the endcap) stayed 0.5
    of the data's error off in every known answer, whatever the boundary of U; that class reads the difference
    between a barrel and an endcap muon, which a step function in |y| (bins of 0.4) may get wrong.
 U  free where the softer muon's lower bin edge is below the boundary, 1 elsewhere.
 20 rounds by turns (10 before; the last move was still 1e-2 to 1e-1).

step "known" (first): the known answer through the kernel, pseudo-data with the made-up distortion of the pair
 and the DATA's measured efficiency curve of the softer muon (as z_u_boundary_scan.py), at zero parameters and
 with a = +1e-3 injected.  Three tables: step function in |y| with the boundary at 30 (the reference: it must
 give about the numbers of the scan), interpolated in |y| at 30, interpolated at 25.
step "data": the tables on the data, boundary 30 (ATLAS, the main one; CMS), boundary 25 (ATLAS); closure, R,
 the shift against the full-simulation truth, and what the cross-checks move, in statistical errors.

Written before looking (2026-11-28, 15:40):
 K1  interpolating T in |y| brings the largest charge-statistic difference per cell and class below 0.32 (from
     about 0.53).  Probability 0.5.
 K2  with the boundary at 30 and T interpolated, the largest projected shift is within 0.1 of the step
     version's in both scenarios (the scan: 0.35 at zero, 0.53 with a injected).  Probability 0.6.
 K3  the boundary at 25 gives a larger largest shift than 30 in the zero scenario.  Probability 0.8.
 D1  data: boundary 25 against 30 moves no parameter by more than 0.5 statistical errors.  Probability 0.5.
 D2  data: the closure along the softer muon is worse than in the second version (4/14) but below 60/14; the
     harder muon's below 60/10.  Probability 0.5.

usage: python -B z_weights_v3.py known|data     (GPU)
"""
import gc
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import z_u_absorption_check as C  # noqa: E402
import z_u_boundary_scan as SC  # noqa: E402

Z1, Z2, GG, G3, DA = C.Z1, C.Z2, C.GG, C.G3, C.DA
NPT, NY, NU, PARS, LINE, Y_E, CELLS, QT = C.NPT, C.NY, C.NU, C.PARS, C.LINE, Z1.Y_E, Z1.CELLS, Z1.QT
BOUNDARY, CROSS, ROUNDS = 30.0, 25.0, 20


class Tables3(C.TablesBelow):
    """T interpolated in ln(1 + pair pT) and in |y|; U free below p_free."""

    def __init__(self, gen, kp, w_rows, p_free):
        super().__init__(gen, kp, w_rows, p_free)
        base = w_rows[kp["idx"]]
        iy = np.clip(np.searchsorted(Y_E, kp["absy"], side="right") - 1, 0, NY - 1)
        sw, sy = np.bincount(iy, weights=base, minlength=NY), np.bincount(iy, weights=base * kp["absy"], minlength=NY)
        self.yc = np.where(sw > 0, sy / np.where(sw > 0, sw, 1.0), 0.5 * (Y_E[1:] + Y_E[:-1]))
        j0 = np.clip(np.searchsorted(self.yc, gen["absy"], side="right") - 1, 0, NY - 2)
        self.f = np.clip((gen["absy"] - self.yc[j0]) / (self.yc[j0 + 1] - self.yc[j0]), 0.0, 1.0)
        self.sel = [np.flatnonzero(j0 == j) for j in range(NY - 1)]

    def t_rows(self):
        out = np.ones(self.gx.size)
        for j, m in enumerate(self.sel):
            x, f = self.gx[m], self.f[m]
            out[m] = np.interp(x, self.xc[:, j], self.t[:, j]) * (1.0 - f) + np.interp(x, self.xc[:, j + 1], self.t[:, j + 1]) * f
        return out


def make(kind, gen, kp, w_rows, p_free):
    return (Tables3 if kind == "interpolated" else C.TablesBelow)(gen, kp, w_rows, p_free)


def projection():
    cfg = np.load(os.path.join(DA.PARTS, "config_D.npz"), allow_pickle=True)
    used = cfg["used_Z"]
    nz = 3 * int(used.sum())
    proj = (cfg["Ainv"] @ cfg["J"].T @ np.linalg.inv(cfg["C"]))[:, :nz]
    return proj, np.sqrt(np.diag(cfg["V_stat"])), (lambda s: G3.stats3("Z", s)[0][used].reshape(-1))


def known():
    eff, x, y = SC.efficiency()
    truth = lambda g: (1.0 + g["pt"] / 50.0) ** -0.5 * (1.0 - 0.1 * g["absy"]) * eff(g["lo"])
    files = sorted(glob.glob(os.path.join(Z1.DATA, "part_*.bin")))
    n_data = float(np.load(os.path.join(HERE, "z_softer_muon_turn_on.npz"))["d_total"])
    proj, err, flat = projection()
    scen = ("zero", "a")
    variants = (("step", BOUNDARY), ("interpolated", BOUNDARY), ("interpolated", CROSS))
    GG.setup()
    b = Z1.rows(files[24:48])
    wb_rows = truth(Z2.gen_of(b))
    mD = C.indexed_model(Z1.pool_of(b), [74270901], 1)
    del b
    targets = {}
    for sc in scen:
        kb = C.kernel_pairs(mD, C.theta_of(sc))
        wb = wb_rows[kb["idx"]]
        wb = wb * (n_data / wb.sum())
        targets[sc] = (np.bincount(Z1.tbin(kb["pt"], kb["absy"]), weights=wb, minlength=NPT * NY), np.bincount(Z2.ubin(kb["lo"], kb["hi"]), weights=wb, minlength=NU))
    GG.free(mD)
    del mD, wb_rows, kb, wb
    gc.collect()
    torch.cuda.empty_cache()
    a = Z1.rows(files[:24])
    gen, pool = Z2.gen_of(a), Z1.pool_of(a)
    w_true = truth(gen)
    del a
    mK = C.indexed_model(pool, [74270902], 1)
    kp = C.kernel_pairs(mK, None)
    GG.free(mK)
    del mK
    gc.collect()
    torch.cuda.empty_cache()
    found, res = {}, {"line": LINE, "rounds": ROUNDS, "fit": {}, "shift_in_errors": {}, "per_class": {}}
    for sc in scen:
        for kind, p in variants:
            tb = make(kind, gen, kp, np.ones(gen["pt"].size), p)
            move = tb.fit(*targets[sc], rounds=ROUNDS)
            cl = tb.closure(targets[sc][0], np.clip(targets[sc][0], 1.0, None), targets[sc][1], np.clip(targets[sc][1], 1.0, None))
            key = "%s | %s, boundary %g" % (sc, kind, p)
            found[key] = tb.rows()
            res["fit"][key] = {"last_move": move, "closure": cl}
            print("tables %-34s last move %.1e ; closure " % (key, move) + " ".join("%s %.0f/%d" % (k, *v) for k, v in cl.items()), flush=True)
    del kp
    gc.collect()
    mS = C.indexed_model(pool, [74270903], 2)
    print("\n=== known answer: shift of the fitted parameters in statistical errors ; per cell and class, largest difference in the data's errors ===")
    print("%-34s " % "" + " ".join("%8s" % p for p in PARS) + " | largest |   mean   vari      Q")
    for sc in scen:
        st = C.sums(mS, w_true, C.theta_of(sc))
        for kind, p in variants:
            key = "%s | %s, boundary %g" % (sc, kind, p)
            sf = C.sums(mS, found[key], C.theta_of(sc))
            sh = -(proj @ (flat(sf) - flat(st))) / err
            w, wh = C.per_class(sf, st, n_data)
            res["shift_in_errors"][key], res["per_class"][key] = sh.tolist(), {"largest": w, "where": wh}
            print("%-34s " % key + " ".join("%+8.2f" % v for v in sh) + " | %7.2f | %+6.2f %+6.2f %+6.2f" % (np.abs(sh).max(), w["mean"], w["variance"], w["Q"]))
    with open(os.path.join(HERE, "z_weights_v3_known.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


def data():
    with open(os.path.join(Z1.ROOT, "probes", "2026-11-28_z_angular_coefficients", "coefficients.json"), encoding="utf-8") as f:
        tab = json.load(f)
    with open(os.path.join(Z1.ROOT, "probes", "2026-11-28_background_unified", "ss_template.json"), encoding="utf-8") as f:
        sst = json.load(f)["data"]["Z"]
    k_cell = np.array([sst[str(c)]["share_k_linear"] / sst[str(c)]["SS_over_OS"] for c in CELLS])
    rec = np.load(os.path.join(HERE, "z_weight_recipe.npz"))
    files = sorted(glob.glob(os.path.join(Z1.DATA, "part_*.bin")))
    a = Z1.rows(files[:24])
    wa = {"ATLAS": Z1.angular(a, tab["ATLAS_regularised"], rec["own_ATLAS"]), "CMS": Z1.angular(a, tab["CMS"], rec["own_CMS"])}
    gen, pool = Z2.gen_of(a), Z1.pool_of(a)
    del a
    GG.setup()
    kp = Z2.kernel_pairs(pool, [74270911])
    d_os, d_ss = Z2.data_pairs("dimuon_pairs_v1"), Z2.data_pairs("dimuon_pairs_ss_v1")
    kss = k_cell[d_ss["row"]]
    hist = lambda idx, n, w=None: np.bincount(idx, weights=w, minlength=n).astype(np.float64)
    tt, tu = (Z1.tbin(d["pt"], d["absy"]) for d in (d_os, d_ss)), None
    t_os, t_ss = tt
    u_os, u_ss = Z2.ubin(d_os["lo"], d_os["hi"]), Z2.ubin(d_ss["lo"], d_ss["hi"])
    tgt_t, var_t = hist(t_os, NPT * NY) - hist(t_ss, NPT * NY, kss), hist(t_os, NPT * NY) + hist(t_ss, NPT * NY, kss ** 2)
    tgt_u, var_u = hist(u_os, NU) - hist(u_ss, NU, kss), hist(u_os, NU) + hist(u_ss, NU, kss ** 2)
    res, weights = {"boundary": BOUNDARY, "cross_check": CROSS, "rounds": ROUNDS}, {}
    print("=== the data: tables with T interpolated in the pair pT and |y| ===")
    for name, coef, p in (("ATLAS, 30", "ATLAS", BOUNDARY), ("CMS, 30", "CMS", BOUNDARY), ("ATLAS, 25", "ATLAS", CROSS)):
        tb = Tables3(gen, kp, wa[coef], p)
        move = tb.fit(tgt_t, tgt_u, rounds=ROUNDS)
        weights[name] = tb.rows()
        cl = tb.closure(tgt_t, var_t, tgt_u, var_u)
        u = tb.u.reshape(Z2.NLO, Z2.NHI)
        col = int(np.searchsorted(Z2.HI_E, 46.0) - 1)
        res[name] = {"last_move": move, "closure": cl, "T_min_max": [float(tb.t.min()), float(tb.t.max())], "U_along_softer_muon_harder_45_to_50": u[:, col].tolist()}
        print(" %-10s last move %.1e ; closure chi2/bins: " % (name, move) + "  ".join("%s %.0f/%d" % (k, *v) for k, v in cl.items()) + " ; T between %.3f and %.3f" % (tb.t.min(), tb.t.max()), flush=True)
        print("     U along the softer muon (harder muon 45 to 50 GeV), by lower edge: " + " ".join("%g:%.3f" % (e, x) for e, x in zip(Z2.LO_E[:-1], u[:, col])))
        if name == "ATLAS, 30":
            np.savez(os.path.join(HERE, "z_weight_recipe_v3.npz"), own_ATLAS=rec["own_ATLAS"], T=tb.t, T_x=tb.xc, T_y=tb.yc, U=tb.u, p_free=p, pt_edges=Z1.PT_E, y_edges=Y_E,
                     lo_edges=Z2.LO_E, hi_edges=Z2.HI_E, k_same_sign_per_cell=k_cell)

    print("=== R, both muons above 25 GeV, by ranges of the pair pT (data: opposite-sign pairs) ===")
    cut_d, cut_m = d_os["lo"] >= 25.0, kp["lo"] >= 25.0
    rng_ = list(zip(QT[:-1], QT[1:]))
    dr = [Z1.wmean(d_os["R"][cut_d & (d_os["pt"] >= lo) & (d_os["pt"] < hi)], np.ones(int((cut_d & (d_os["pt"] >= lo) & (d_os["pt"] < hi)).sum()))) for lo, hi in rng_]
    print("   data        " + " ".join("%+.4f" % v[0] for v in dr))
    res["R"] = {"data": dr}
    for name in weights:
        ww = weights[name][kp["idx"]]
        mr = [Z1.wmean(kp["R"][cut_m & (kp["pt"] >= lo) & (kp["pt"] < hi)], ww[cut_m & (kp["pt"] >= lo) & (kp["pt"] < hi)]) for lo, hi in rng_]
        chi = float(sum((m_[0] - d_[0]) ** 2 / (m_[1] ** 2 + d_[1] ** 2) for m_, d_ in zip(mr, dr)))
        res["R"][name] = {"by_pair_pt": mr, "chi2_against_data": chi}
        print("   %-11s " % name + " ".join("%+.4f" % v[0] for v in mr) + " ; chi2 against the data %.0f / 6" % chi)
    del kp
    gc.collect()
    torch.cuda.empty_cache()

    proj, err, flat = projection()
    old = G3.load_pool_z(os.path.join(DA.PARTS, "pool_Z.npz"))
    st = {"old": flat(DA.sums_of(old, [74270921], 16))}
    del old
    gc.collect()
    torch.cuda.empty_cache()
    mS = C.indexed_model(pool, [74270922], 2)
    for name in weights:
        st[name] = flat(C.sums(mS, weights[name], None))
    res["shift_against_the_full_simulation_truth"], res["cross_checks"] = {}, {}
    print("=== shift against the full-simulation truth (main), and what the cross-checks move against the main one, in statistical errors ===")
    print("%-9s | %-12s | %-18s | %-18s" % ("par", "ATLAS, 30", "CMS minus ATLAS", "25 minus 30"))
    main_ = -(proj @ (st["ATLAS, 30"] - st["old"])) / err
    cms = -(proj @ (st["CMS, 30"] - st["ATLAS, 30"])) / err
    b25 = -(proj @ (st["ATLAS, 25"] - st["ATLAS, 30"])) / err
    for i, p in enumerate(PARS):
        print("%-9s | %+12.2f | %+18.2f | %+18.2f" % (p, main_[i], cms[i], b25[i]))
    res["shift_against_the_full_simulation_truth"] = dict(zip(PARS, main_.tolist()))
    res["cross_checks"] = {"CMS_minus_ATLAS": dict(zip(PARS, cms.tolist())), "boundary_25_minus_30": dict(zip(PARS, b25.tolist()))}
    with open(os.path.join(HERE, "z_weights_v3.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"known": known, "data": data}[sys.argv[1]]()
