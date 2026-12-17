# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): does the table U of the Z weight absorb what the fit is meant
to measure?

U is data over model in bins of the two muon pT, and it covers the Jacobian peak.  The model that it is fitted
with has the uncorrected kernel (all twelve parameters zero).  If the data's scale or resolution differ from the
kernel's, the muon pT spectrum near the peak moves, U follows it, and the weight then changes the mass statistics
that a and kappa are read from.  The known answer of z_weights_v2.py did not test this: its pseudo-data had the
kernel's own scale and resolution and an efficiency that was flat above 30 GeV.

 pseudo-data  24 other files of ZTG1-r through the kernel WITH injected parameters, with the made-up truth of
              z_weights_v2.py: (1 + pT/50)^-0.5 x (1 - 0.1 |y|) in the pair, and an efficiency of the softer muon,
              0 below 8 GeV, 0.8 at 8 GeV rising to 1 at 30 GeV.
 tables       T and U fitted to the pseudo-data with the model at zero parameters, as the data stage would do.
              Two versions of U: all bins free (z_weights_v2.py); only the bins with the softer muon below 30 GeV
              free, the others fixed at 1 (30 GeV is where the made-up efficiency becomes 1).
 reading      the model at the injected parameters, with the found weights against the true weights (same kernel
              draws).  The difference of the statistics is turned into parameters with the linear projection of
              the G3-r configuration (data size): theta-hat - theta-injected = -proj . (found - true).  It is the
              shift a joint fit would suffer from the wrong Z weight; the J/psi rows are taken as untouched.
 scenarios    zero ; a = +1e-3 in both groups ; kappa = +0.07 in both ; d = +1e-3 in both.
              (1e-3 and 0.07: the sizes seen before between the data and the simulation on the Z.)

Checks first:
 C1  the projection itself: the model with the true weights at the injected parameters minus at zero, projected,
     against what the G3-r Jacobian expects for that injection (Z rows only).  Within 15% for the injected
     parameter (the Jacobian is that of the old sample; kappa = 0.07 is not small).
 C2  zero scenario, all bins free: the largest differences per cell and class reproduce the order of
     z_weights_v2.py's known answer (mean 0.30, variance 0.26, Q 0.53 of the data's error; other seeds here).

Written before looking (2026-11-28, 14:45):
 B1  zero injection, all bins free: at least one of the twelve projected shifts beyond 0.32 statistical errors
     (the Q of one class was 0.53 off).  Probability 0.6.
 B2  a injected: the extra shift of a (against the zero scenario) is between 1% and 10% of the injected 1e-3 in
     at least one group, i.e. 0.3 to 3 statistical errors.  Probability 0.5 (below 1%: 0.35; above 10%: 0.15).
 B3  kappa injected: the extra shift of kappa is above 2% of the injected 0.07 in at least one group.  Probability 0.5.
 B4  d injected: the extra shift of d is below 0.32 statistical errors in both groups (U does not see the
     charge).  Probability 0.8.
 B5  with U free only below 30 GeV the extra shifts of a and of kappa are at least three times smaller than with
     all bins free.  Probability 0.6.

usage: python -B z_u_absorption_check.py     (GPU)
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
import z_weights as Z1  # noqa: E402
import z_weights_v2 as Z2  # noqa: E402

GG, G3, DA = Z1.GG, Z1.G3, Z1.DA
CELLS, NPT, NY, LINE = Z1.CELLS, Z1.NPT, Z1.NY, Z1.LINE
NU = Z2.NLO * Z2.NHI
PARS = DA.PARS
SCEN = {"zero": {}, "a": {"a_g0": 1e-3, "a_g1": 1e-3}, "kappa": {"kappa_g0": 0.07, "kappa_g1": 0.07}, "d": {"d_g0": 1e-3, "d_g1": 1e-3}}
P_FREE = 30.0


def theta_of(sc):
    return np.array([float(SCEN[sc].get(p, 0.0)) for p in PARS])


def indexed_model(pool, seed, n_rep):
    """A model whose chunks remember the pair index of every draw, so that weights can be changed afterwards."""
    m = GG.make_model("Z", GG.pool_to_device(pool), np.arange(pool["n"]), seed, n_rep=n_rep, weights=np.arange(pool["n"], dtype=np.float64))
    for ch in m["chunks"]:
        ch["idx"] = torch.round(ch["w"]).to(torch.int64)
    return m


def kernel_pairs(m, theta):
    """Z2.kernel_pairs at given parameters."""
    par = GG.G.par4(theta)
    out = {k: [] for k in ("idx", "pt", "absy", "lo", "hi")}
    with torch.no_grad():
        for ch in m["chunks"]:
            n = ch["n"]
            b, mass, p1, p2 = GG.chunk_entries("Z", ch, par)
            e1, e2 = ch["eta_r"][:n].to(torch.float64), ch["eta_r"][n:].to(torch.float64)
            sel = (b >= 0) & (mass >= 81.0) & (mass < 101.0)
            pz, en = p1 * torch.sinh(e1) + p2 * torch.sinh(e2), p1 * torch.cosh(e1) + p2 * torch.cosh(e2)
            qt = torch.sqrt(torch.clamp(p1 * p1 + p2 * p2 + 2.0 * p1 * p2 * ch["cdphi"], min=0.0))
            for k, v in (("idx", ch["idx"]), ("pt", qt), ("absy", (0.5 * torch.log((en + pz) / (en - pz))).abs()), ("lo", torch.minimum(p1, p2)), ("hi", torch.maximum(p1, p2))):
                out[k].append(v[sel].cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def sums(m, w, theta):
    wt = GG.t(np.asarray(w, dtype=np.float64))
    for ch in m["chunks"]:
        ch["w"] = wt[ch["idx"]]
    return GG.model_sums(m, theta)


def truth(g):
    eff = np.where(g["lo"] >= 8.0, 0.8 + 0.2 * np.clip((g["lo"] - 8.0) / 22.0, 0.0, 1.0), 0.0)
    return (1.0 + g["pt"] / 50.0) ** -0.5 * (1.0 - 0.1 * g["absy"]) * eff


class TablesBelow(Z2.Tables):
    """Z2.Tables with U free only in the bins whose softer-muon lower edge is below p_free; the others stay 1."""

    def __init__(self, gen, kp, w_rows, p_free):
        super().__init__(gen, kp, w_rows)
        self.free = np.repeat(Z2.LO_E[:-1] < p_free, Z2.NHI)

    def fit(self, tgt_t, tgt_u, rounds=10):
        move = np.inf
        for _ in range(rounds):
            wr = self.rows()[self.kp["idx"]]
            hm = np.bincount(self.rt, weights=wr, minlength=NPT * NY)
            ok = (tgt_t > 50.0) & (hm > 0)
            r = np.where(ok, tgt_t / np.where(ok, hm, 1.0), 1.0)
            self.t = self.t * r.reshape(NPT, NY)
            wr = self.rows()[self.kp["idx"]]
            hu = np.bincount(self.ru, weights=wr, minlength=NU)
            has = (hu > 0) & self.free
            ru = np.where(has, np.clip(tgt_u, 0.0, None) / np.where(has, hu, 1.0), 1.0)
            self.u = self.u * ru
            big = has & (tgt_u > 50.0)
            move = max(np.max(np.abs(np.log(r[ok]))), np.max(np.abs(np.log(ru[big]))))
        return float(move)


def per_class(s_found, s_true, n_data):
    """Largest difference of mean, variance and Q per cell and class, in the data's statistical errors."""
    worst, where = {"mean": 0.0, "variance": 0.0, "Q": 0.0}, {}
    tot = s_true[:, 0].sum()
    for cc in range(len(CELLS)):
        for cls in range(4):
            sel = np.arange(288).reshape(len(CELLS), 12, 4)[cc, :, cls]
            f, t = s_found[sel].sum(axis=0), s_true[sel].sum(axis=0)
            if t[9] < 200:
                continue
            n_exp = n_data * t[0] / tot

            def mom(x):
                mu, m2, m3, m4, q1, q2 = (x[i] / x[0] for i in (1, 2, 3, 4, 5, 6))
                var = m2 - mu * mu
                return mu, var, m4 - 4 * mu * m3 + 6 * mu * mu * m2 - 3 * mu ** 4, q1, q2 - q1 * q1
            a, b = mom(f), mom(t)
            d = {"mean": (a[0] - b[0]) / np.sqrt(b[1] / n_exp), "variance": (a[1] - b[1]) / np.sqrt((b[2] - b[1] ** 2) / n_exp), "Q": (a[3] - b[3]) / np.sqrt(b[4] / n_exp)}
            for k, v in d.items():
                if abs(v) > abs(worst[k]):
                    worst[k], where[k] = float(v), "cell %d class %d" % (CELLS[cc], cls)
    return worst, where


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    files = sorted(glob.glob(os.path.join(Z1.DATA, "part_*.bin")))
    n_data = float(np.load(os.path.join(HERE, "z_softer_muon_turn_on.npz"))["d_total"])
    cfg = np.load(os.path.join(DA.PARTS, "config_D.npz"), allow_pickle=True)
    used = cfg["used_Z"]
    nz = 3 * int(used.sum())
    proj = (cfg["Ainv"] @ cfg["J"].T @ np.linalg.inv(cfg["C"]))[:, :nz]
    JZ = cfg["J"][:nz]
    err = np.sqrt(np.diag(cfg["V_stat"]))
    flat = lambda s: G3.stats3("Z", s)[0][used].reshape(-1)
    GG.setup()

    # 1. the pseudo-data, at every scenario's parameters
    b = Z1.rows(files[24:48])
    wb_rows = truth(Z2.gen_of(b))
    mD = indexed_model(Z1.pool_of(b), [74250901], 1)
    del b
    targets = {}
    for sc in SCEN:
        kb = kernel_pairs(mD, theta_of(sc))
        wb = wb_rows[kb["idx"]]
        wb = wb * (n_data / wb.sum())
        targets[sc] = (np.bincount(Z1.tbin(kb["pt"], kb["absy"]), weights=wb, minlength=NPT * NY), np.bincount(Z2.ubin(kb["lo"], kb["hi"]), weights=wb, minlength=NU))
        print("pseudo-data %-5s: %d pair-draws in the window" % (sc, kb["idx"].size))
    GG.free(mD)
    del mD, wb_rows, kb, wb
    gc.collect()
    torch.cuda.empty_cache()

    # 2. the model at zero parameters, the tables
    a = Z1.rows(files[:24])
    gen = Z2.gen_of(a)
    pool = Z1.pool_of(a)
    w_true = truth(gen)
    del a
    mK = indexed_model(pool, [74250902], 1)
    kp = kernel_pairs(mK, None)
    GG.free(mK)
    del mK
    gc.collect()
    torch.cuda.empty_cache()
    found, res = {}, {"scenarios": {k: v for k, v in SCEN.items()}, "p_free": P_FREE, "n_data": n_data, "stat_error": dict(zip(PARS, err.tolist())), "fit": {}}
    for sc, (kt, ku) in targets.items():
        for ver in ("all bins free", "free below 30 GeV"):
            tb = Z2.Tables(gen, kp, np.ones(gen["pt"].size)) if ver == "all bins free" else TablesBelow(gen, kp, np.ones(gen["pt"].size), P_FREE)
            move = tb.fit(kt, ku)
            cl = tb.closure(kt, np.clip(kt, 1.0, None), ku, np.clip(ku, 1.0, None))
            found[sc, ver] = tb.rows()
            u = tb.u.reshape(Z2.NLO, Z2.NHI)
            col = int(np.searchsorted(Z2.HI_E, 46.0) - 1)
            res["fit"]["%s | %s" % (sc, ver)] = {"last_move": move, "closure": cl, "U_along_softer_muon_harder_45_to_50": u[:, col].tolist()}
            print("tables %-5s | %-18s: last move %.1e ; closure " % (sc, ver, move) +" ".join("%s %.0f/%d" % (k, *v) for k, v in cl.items()))
            print("      U along the softer muon (harder muon 45 to 50 GeV), from 20 GeV: " + " ".join("%g:%.3f" % (e, x) for e, x in zip(Z2.LO_E[:-1], u[:, col]) if 20 <= e < 50))
    del kp
    gc.collect()

    # 3. the statistics at the injected parameters
    mS = indexed_model(pool, [74250903], 2)
    s0 = sums(mS, w_true, None)
    res["C1"], res["shift"], res["per_class"] = {}, {}, {}
    print("\n=== C1: the projection recovers an injection (true weights; recovered against expected from the G3-r Jacobian) ===")
    st = {}
    for sc in SCEN:
        th = theta_of(sc)
        st[sc] = sums(mS, w_true, th)
        if sc == "zero":
            continue
        rec, exp = proj @ (flat(st[sc]) - flat(s0)), proj @ (JZ @ th)
        res["C1"][sc] = {p: [float(rec[i]), float(exp[i])] for i, p in enumerate(PARS) if th[i] != 0}
        print("  %-5s " % sc + " ; ".join("%s recovered %+.3e expected %+.3e (ratio %.3f)" % (p, rec[i], exp[i], rec[i] / exp[i]) for i, p in enumerate(PARS) if th[i] != 0))
    print("\n=== shift of the fitted parameters caused by the found weights, in statistical errors ===")
    for ver in ("all bins free", "free below 30 GeV"):
        print("--- U: %s ---" % ver)
        print("%-9s " % "par" + " ".join("%9s" % sc for sc in SCEN) + "   | extra against zero: " + " ".join("%9s" % sc for sc in list(SCEN)[1:]))
        sh = {}
        for sc in SCEN:
            sf = sums(mS, found[sc, ver], theta_of(sc))
            sh[sc] = -(proj @ (flat(sf) - flat(st[sc])))
            w, wh = per_class(sf, st[sc], n_data)
            res["per_class"]["%s | %s" % (sc, ver)] = {"largest": w, "where": wh}
        for i, p in enumerate(PARS):
            print("%-9s " % p + " ".join("%+9.2f" % (sh[sc][i] / err[i]) for sc in SCEN) + "   |                     " + " ".join("%+9.2f" % ((sh[sc][i] - sh["zero"][i]) / err[i]) for sc in list(SCEN)[1:]))
        res["shift"][ver] = {sc: dict(zip(PARS, sh[sc].tolist())) for sc in SCEN}
        for sc in list(SCEN)[1:]:
            th = theta_of(sc)
            print("   %-5s injected: extra shift over the injected value: " % sc + " ; ".join("%s %+.4f" % (p, (sh[sc][i] - sh["zero"][i]) / th[i]) for i, p in enumerate(PARS) if th[i] != 0))
        print("   per cell and class, largest difference in the data's errors (line %.2f):" % LINE)
        for sc in SCEN:
            r = res["per_class"]["%s | %s" % (sc, ver)]
            print("      %-5s " % sc + " ; ".join("%s %+.2f (%s)" % (k, r["largest"][k], r["where"].get(k, "-")) for k in ("mean", "variance", "Q")))
    with open(os.path.join(HERE, "z_u_absorption_check.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
