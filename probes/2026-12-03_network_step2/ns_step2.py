# -*- coding: utf-8 -*-
"""Step two of the network route, closed world: the fields also learn what does not depend on phi (probe; GPU).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.

Ziqing 2026-12-03: "do step two of the network first".  Version 1 learnt E(eta, phi) and O(eta, phi) on top of the
twelve-parameter layer and could not fix anything that does not depend on phi: every row carried one free offset per
(eta+, eta-, delta-phi) group.  Step two drops the layer and lets the fields learn all of it:

    r' = c + (1 + K(eta)) (r - c) + E(eta, phi) + q (pT/45) O(eta, phi) - L(eta) / pT      (base: the bare kernel)

    E, O   fine grid 48 x 96 as before.  The phi-mean of E is now the mass scale at that eta; the phi-mean of O is
           the direction "d".
    K      stretch of the kernel's random part (the resolution), 48 values in eta
    L      energy loss in GeV, 48 values in eta
Rows (this route's own; version 1 of step two, closed world only):
    phi rows    as before: mean mass of the (eta+, phi+, eta-, phi-) row, one free offset per group -> phi-structure
    group rows  NEW: for each (eta+, eta-, delta-phi) group, summed over phi+: the window mean and the window
                variance of the mass -> scale, energy loss (through the muons' pT: J/psi against Z), stretch
    Why two kinds.  What depends on phi needs no absolute calibration: background, line shape and the truth's scale
    drop out with the offset.  What does not depend on phi is a few hundred numbers, where a background treatment
    per group is affordable.  The window here is the wide one of version 1.  Which window the group rows use on the
    data (wide, or the fixed 2 sigma68 of the kappa decision of 2026-12-03) has to be settled with pseudo-data that
    have background and tails; it is not settled here.
Priors: E, O as before (bin averages + smoothness, nw_closed_form.priors).  K: 0.15 per coarse eta bin, L: 3 MeV
    (the twelve-parameter priors of kappa and eps), with first differences in eta built the same way.

World S (closed): pseudo-data = the kernel + the twelve-parameter layer at B (a, kappa, d, eps of kbase2, by |eta|
    group of width 0.6) + the simulated map as the phi-structure of O; model = the bare kernel.  Noise of the
    data's size: phi rows as in world M; group mean: v / N; group variance: (m4 - v^2) / N, each with the model's
    own share added (N: the data's pairs in the group; v, m4 from the truth pass).

Stages (NS_STAGE):
  ka     KS0  the chain with the truth layer (no map) reproduces the engine's mass at B: largest difference below
              1e-9 GeV (Z) and 1e-10 GeV (J/psi)
         KS1  autograd against central differences for one unknown of each kind (E, O, K, L), on the three
              statistics: largest difference below 1e-4 of the column's largest element
  world  KS2  no noise: the solution lowers the chi2 of the group rows below 1 percent of its value at zero fields
         then three noise replicas (seeds 20261301 + k): truth minus estimate in posterior errors, tiers
Written before any run (2026-12-03; probability):
  WS1 (0.6) the scale (phi-mean of E in the 8 coarse eta bins): truth minus estimate in posterior errors has rms
            0.7 to 1.3 over the three replicas (24 numbers).
  WS2 (0.6) K: "fixed by the data" (posterior error / prior below 0.316) in all 8 bins; its pulls have rms 0.7 to 1.3.
  WS3 (0.5) L: at least 6 of the 8 bins are "partly" (0.316 to 0.949).
  WS4 (0.75) the average over eta of the phi-mean of O (the common "d") is "back to the prior" (above 0.949).
  WS4b (0.5) at least 5 of the 7 differences of the phi-mean of O between neighbouring eta bins are "fixed by the data".
  WS5 (0.6) the posterior correlation between the scale and L in the same eta bin is above +0.8 in all 8 bins.
  WS6 (0.6) the phi-structure of O is found as before: fine-grid correlation with the map above 0.88 in every
            replica (0.913 in version 1, where the layer was given).
usage: NS_STAGE=ka|world python -B ns_step2.py   (NC_SMOKE=1: the small pools, wiring only)
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_network_joint"))
os.environ.setdefault("NJ_STAGE", "ka")
import nj_joint as NJ  # noqa: E402

C, CF, DEV, F64 = NJ.C, NJ.CF, NJ.DEV, NJ.F64
NEg, NPg, NG, NBIN = 48, 96, 48 * 96, NJ.NBIN
NU = 2 * NG + 2 * NEg
OFF = {"E": 0, "O": NG, "K": 2 * NG, "L": 2 * NG + NEg}
PRI = {"K": 0.15, "L": 3e-3}
STAGE = os.environ.get("NS_STAGE", "ka")
SMOKE, TAG = NJ.SMOKE, NJ.TAG
ELL = 0.25
CHUNK = 1_000_000
ETA_ROW = -2.35 + 0.1 * np.arange(NEg)
G_ROW = np.minimum((np.abs(ETA_ROW) / 0.6).astype(int), 3)              # the layer's |eta| group of a fine eta row
SCALE = torch.cat([NJ.SCALE, torch.full((NEg,), PRI["K"], dtype=F64, device=DEV), torch.full((NEg,), PRI["L"], dtype=F64, device=DEV)])


class Chain2:
    """Pairs of one resonance from the cache of nc_extract.py / nj_extract.py; the base is the bare kernel."""

    def __init__(self, path, pair_stride=1, pair_offset=0):
        z = np.load(path)
        sl = slice(pair_offset, None, pair_stride)
        f64 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=F64, device=DEV)
        self.n = int(z["w"][sl].size)
        self.par = {k: np.asarray(z["par_" + k], float) for k in ("a", "d", "kappa", "eps")}
        pad = lambda k: f64(np.concatenate([self.par[k], [0.0]]))
        self.tab = (pad("a"), pad("d"), pad("kappa"), pad("eps"))
        self.cmap = f64(z["cmap"]).reshape(-1)
        self.cmap_np = np.asarray(z["cmap"], float)
        for s, q in (("p", 1.0), ("n", -1.0)):
            g = torch.as_tensor(z["grp_" + s][sl].astype(np.int64), device=DEV)
            r, c, gpt, ptd, er, eg, pg = (f64(z[k + "_" + s][sl]) for k in ("r", "c", "gpt", "ptd", "er", "eg", "pg"))
            corr = g < 4
            cell = (torch.clamp(((eg + 2.4) * (48 / 4.8)).to(torch.int64), 0, 47) * 96
                    + torch.clamp(((pg + np.pi) * (96 / (2.0 * np.pi))).to(torch.int64), 0, 95))
            for name, v in (("g", g), ("r", r), ("c", c), ("gpt", gpt), ("ipt", 1.0 / ptd), ("corr", corr), ("cell", cell),
                            ("fo", torch.where(corr, q * ptd / 45.0, torch.zeros_like(ptd))), ("ch", torch.cosh(er)), ("sh", torch.sinh(er))):
                setattr(self, name + "_" + s, v)
            del r, c, gpt, ptd, er, eg, pg
        self.cdphi, self.w, self.m_off = f64(z["cdphi"][sl]), f64(z["w"][sl]), f64(z["m_off"][sl])
        self.bin = torch.as_tensor(z["row"][sl].astype(np.int64), device=DEV)

    def index(self, sl):
        """Positions in the unknown vector of the eight leaves of a slice: E, O, K, L of the positive muon, then of the negative."""
        out = []
        for s in "pn":
            c = getattr(self, "cell_" + s)[sl]
            row = torch.div(c, NPg, rounding_mode="floor")
            out += [c, c + NG, row + OFF["K"], row + OFF["L"]]
        return out

    def gather(self, x, sl):
        return [x[i] for i in self.index(sl)]

    def truth(self, sl, with_map=True):
        out = []
        for s in "pn":
            g, c = getattr(self, "g_" + s)[sl], getattr(self, "cell_" + s)[sl]
            a, d, kap, eps = (t[g] for t in self.tab)
            out += [a, d + self.cmap[c] if with_map else d, kap, eps]
        return out

    def mass(self, vals=None, sl=None):
        """vals: None (bare kernel) or the eight per-muon tensors of gather() / truth()."""
        g = (lambda a: a) if sl is None else (lambda a: a[sl])
        p = []
        for k, s in enumerate("pn"):
            r = g(getattr(self, "r_" + s))
            if vals is None:
                rp = r
            else:
                E, O, K, L = vals[4 * k:4 * k + 4]
                c = g(getattr(self, "c_" + s))
                rp = torch.where(g(getattr(self, "corr_" + s)),
                                 c + (1.0 + K) * (r - c) + E + g(getattr(self, "fo_" + s)) * O - L * g(getattr(self, "ipt_" + s)), r)
            p.append(g(getattr(self, "gpt_" + s)) / (1.0 + rp))
        p1, p2 = p
        mm = C.M_MU * C.M_MU
        e1 = torch.sqrt(p1 * p1 * g(self.ch_p) ** 2 + mm)
        e2 = torch.sqrt(p2 * p2 * g(self.ch_n) ** 2 + mm)
        return torch.sqrt(torch.clamp(2.0 * mm + 2.0 * (e1 * e2 - p1 * p2 * (g(self.cdphi) + g(self.sh_p) * g(self.sh_n))), min=0.0))


class Block2:
    """One resonance: phi rows (means, offsets per group) and group rows (window mean and variance)."""

    def __init__(self, res, pair_stride=1, pair_offset=0):
        cfg = NJ.RES[res]
        self.res, self.m0, self.lo, self.hi, self.tau = res, cfg["m0"], cfg["lo"], cfg["hi"], cfg["tau"]
        self.ch = ch = Chain2(cfg["cache"], pair_stride, pair_offset)
        d = np.load(cfg["data"])["sums"]
        dfold = d if cfg["wi"] is None else d[cfg["wi"]]
        s0d, _, var_d = C.data_rows(dfold.sum(axis=0))
        self.G = 0
        R, _ = self.sums(None)
        neff = (R[0] ** 2 / torch.clamp(R[2], min=1e-300)).cpu().numpy()
        ok = (s0d >= 100) & (neff >= 100) & np.isfinite(var_d) & (var_d > 0)
        self.bins = np.flatnonzero(ok)
        self.nrow = int(self.bins.size)
        self.tb = torch.as_tensor(self.bins, device=DEV)
        g, self.G = C.groups_of(self.bins)
        self.grp = torch.as_tensor(g, device=DEV)
        lut = torch.full((NBIN,), -1, dtype=torch.int64, device=DEV)
        lut[self.tb] = torch.arange(self.nrow, device=DEV)
        self.rid = lut[ch.bin]
        self.gid = torch.where(self.rid >= 0, self.grp[torch.clamp(self.rid, min=0)], torch.full_like(self.rid, -1))
        self.var_d = torch.as_tensor(var_d[ok], device=DEV)
        self.Ng = torch.as_tensor(np.bincount(g, weights=s0d[ok], minlength=self.G), device=DEV)

    def chunks(self):
        return [slice(a, min(a + CHUNK, self.ch.n)) for a in range(0, self.ch.n, CHUNK)]

    def soft(self, m):
        return torch.sigmoid((m - self.lo) / self.tau) * torch.sigmoid((self.hi - m) / self.tau)

    def vals(self, x, sl):
        if x is None:
            return None
        if isinstance(x, str):
            return self.ch.truth(sl, with_map=(x == "truth"))
        return self.ch.gather(x, sl)

    def sums(self, x):
        """One pass.  Per row bin: sum ws, ws x, ws^2, ws^2 x, ws^2 x^2.  Per group: sum ws x^k (k = 0..4), ws^2."""
        ch = self.ch
        R = torch.zeros((5, NBIN), dtype=F64, device=DEV)
        Gs = torch.zeros((6, max(self.G, 1)), dtype=F64, device=DEV)
        with torch.no_grad():
            for sl in self.chunks():
                m = ch.mass(self.vals(x, sl), sl)
                ws, xx, b = ch.w[sl] * self.soft(m), m - self.m0, ch.bin[sl]
                for a, v in enumerate((ws, ws * xx, ws * ws, ws * ws * xx, ws * ws * xx * xx)):
                    R[a].index_add_(0, b, v)
                if self.G:
                    ok = self.gid[sl] >= 0
                    gi, wo, xo = self.gid[sl][ok], ws[ok], xx[ok]
                    for k in range(5):
                        Gs[k].index_add_(0, gi, wo * xo ** k)
                    Gs[5].index_add_(0, gi, wo * wo)
        return R, Gs

    def stats(self, x):
        """-> dict: phi rows (mean, variance of the mean), groups (mu, v, m4, effective pairs, sum of weights)."""
        R, Gs = self.sums(x)
        s0 = torch.clamp(R[0], min=1e-30)
        mean = R[1] / s0
        var_m = (R[4] - 2.0 * mean * R[3] + mean * mean * R[2]) / s0 ** 2
        T0 = torch.clamp(Gs[0], min=1e-30)
        mu = Gs[1] / T0
        m2, m3, m4 = Gs[2] / T0, Gs[3] / T0, Gs[4] / T0
        v = m2 - mu * mu
        c4 = m4 - 4.0 * mu * m3 + 6.0 * mu * mu * m2 - 3.0 * mu ** 4
        return {"mean_all": mean, "s0_all": s0, "mean": mean[self.tb], "var_m": var_m[self.tb], "mu": mu, "v": v, "c4": c4,
                "neff": T0 ** 2 / torch.clamp(Gs[5], min=1e-300), "T0": T0}

    def stats_and_jac(self, x):
        ch = self.ch
        st = self.stats(x)
        Jr = torch.zeros((self.nrow, NU), dtype=F64, device=DEV)
        Jm = torch.zeros((self.G, NU), dtype=F64, device=DEV)
        Jv = torch.zeros((self.G, NU), dtype=F64, device=DEV)
        for sl in self.chunks():
            idx = ch.index(sl)
            leaves = [x[i].detach().clone().requires_grad_(True) for i in idx]
            m = ch.mass(leaves, sl)
            ws, xx, b = ch.w[sl] * self.soft(m), m - self.m0, ch.bin[sl]
            rid, gid = self.rid[sl], self.gid[sl]
            ok = rid >= 0
            okf, gi = ok.to(F64), torch.clamp(gid, min=0)
            dev = xx - st["mu"][gi]
            sA = torch.sum(okf * ws * (xx - st["mean_all"][b]) / st["s0_all"][b])
            sB = torch.sum(okf * ws * dev / st["T0"][gi])
            sC = torch.sum(okf * ws * (dev * dev - st["v"][gi]) / st["T0"][gi])
            gA = torch.autograd.grad(sA, leaves, retain_graph=True)
            gB = torch.autograd.grad(sB, leaves, retain_graph=True)
            gC = torch.autograd.grad(sC, leaves)
            r_ok, g_ok = rid[ok], gid[ok]
            for k in range(8):
                ik = idx[k][ok]
                Jr.index_put_((r_ok, ik), gA[k][ok], accumulate=True)
                Jm.index_put_((g_ok, ik), gB[k][ok], accumulate=True)
                Jv.index_put_((g_ok, ik), gC[k][ok], accumulate=True)
            del leaves, m, gA, gB, gC
        return st, Jr, Jm, Jv

    def white(self, V, w):
        V2 = V if V.dim() == 2 else V[:, None]
        sw = torch.zeros(self.G, dtype=F64, device=DEV).index_add_(0, self.grp, w)
        m = torch.zeros((self.G, V2.shape[1]), dtype=F64, device=DEV).index_add_(0, self.grp, w[:, None] * V2) / torch.clamp(sw, min=1e-300)[:, None]
        out = (V2 - m[self.grp]) * torch.sqrt(w)[:, None]
        return out if V.dim() == 2 else out[:, 0]

    def pseudo(self, seed):
        """World S: rows of the truth (layer at B + map) plus noise of the data's size (seed None: no noise)."""
        t, b = self.stats("truth"), self.stats(None)
        var_r = self.var_d + b["var_m"]
        var_mu = t["v"] * (1.0 / self.Ng + 1.0 / t["neff"])
        var_v = torch.clamp(t["c4"] - t["v"] ** 2, min=1e-300) * (1.0 / self.Ng + 1.0 / t["neff"])
        y = {"r": t["mean"].clone(), "mu": t["mu"].clone(), "v": t["v"].clone()}
        if seed is not None:
            rng = np.random.default_rng(seed)
            for k, var in (("r", var_r), ("mu", var_mu), ("v", var_v)):
                y[k] = y[k] + torch.as_tensor(rng.standard_normal(var.numel()), device=DEV) * torch.sqrt(var)
        return {"y_r": y["r"], "w_r": 1.0 / var_r, "y_mu": y["mu"], "w_mu": 1.0 / var_mu, "y_v": y["v"], "w_v": 1.0 / var_v}

    def chi2(self, st, d):
        return [float(torch.sum(self.white(d["y_r"] - st["mean"], d["w_r"]) ** 2)), float(torch.sum(d["w_mu"] * (d["y_mu"] - st["mu"]) ** 2)),
                float(torch.sum(d["w_v"] * (d["y_v"] - st["v"]) ** 2))]


def prior(ell):
    Pb, Ps = CF.priors(ell)
    P = np.zeros((NU, NU))
    P[:2 * NG, :2 * NG] = Pb + Ps
    for name in ("K", "L"):
        off, sig = OFF[name], PRI[name]
        for be in range(8):
            cells = off + np.arange(be * 6, be * 6 + 6)
            P[np.ix_(cells, cells)] += (1.0 / 6.0) ** 2 / sig ** 2
        wgt = 1.0 / (sig * 0.1 / (0.6 * ell)) ** 2
        a, b = off + np.arange(1, NEg), off + np.arange(0, NEg - 1)
        for i, j, v in ((a, a, wgt), (b, b, wgt), (a, b, -wgt), (b, a, -wgt)):
            np.add.at(P, (i, j), v)
    return torch.as_tensor(P, dtype=F64, device=DEV)


def objective(blocks, data, x, P):
    parts = [B.chi2(B.stats(x), d) for B, d in zip(blocks, data)]
    return float(sum(sum(p) for p in parts) + x @ (P @ x)), parts


def solve(blocks, data, ell, iters=14, tol=1e-3, log=None):
    """Gauss-Newton with step halving on [E, O, K, L].  -> x, chi2 parts per block, prior term, H, iterations."""
    P = prior(ell)
    x = torch.zeros(NU, dtype=F64, device=DEV)
    f0, parts = objective(blocks, data, x, P)
    H = None
    for it in range(iters):
        H = P.clone()
        g = -(P @ x)
        for B, d in zip(blocks, data):
            st, Jr, Jm, Jv = B.stats_and_jac(x)
            Jw, rw = B.white(Jr, d["w_r"]), B.white(d["y_r"] - st["mean"], d["w_r"])
            H += Jw.T @ Jw
            g += Jw.T @ rw
            del Jr, Jw
            for J, y, f, w in ((Jm, d["y_mu"], st["mu"], d["w_mu"]), (Jv, d["y_v"], st["v"], d["w_v"])):
                Js = J * torch.sqrt(w)[:, None]
                H += Js.T @ Js
                g += Js.T @ ((y - f) * torch.sqrt(w))
            del Jm, Jv
        dx = torch.linalg.solve(H, g)
        lam = 1.0
        for _ in range(5):
            f1, p1 = objective(blocks, data, x + lam * dx, P)
            if f1 <= f0:
                break
            lam *= 0.5
        x, step = x + lam * dx, float(torch.max(torch.abs(lam * dx) / SCALE))
        if log:
            log("    iteration %d: objective %.1f -> %.1f (step factor %.3g, largest move %.3g of the scale)" % (it + 1, f0, f1, lam, step))
        f0, parts = f1, p1
        if step < tol:
            break
    pr = float(x @ (P @ x))
    return x, parts, pr, H, P, it + 1


def truth_vector(ch):
    a, d, kap, eps = (ch.par[k] for k in ("a", "d", "kappa", "eps"))
    E = np.repeat(a[G_ROW], NPg)
    O = np.repeat(d[G_ROW], NPg) + ch.cmap_np.reshape(-1)
    return torch.as_tensor(np.concatenate([E, O, kap[G_ROW], eps[G_ROW]]), dtype=F64, device=DEV)


def functionals():
    """Rows of A: 8 x scale (phi-mean of E per coarse eta bin), 8 x phi-mean of O, 8 x K, 8 x L, the common d, 7 differences of d."""
    A = np.zeros((40, NU))
    for be in range(8):
        rows = np.arange(be * 6, be * 6 + 6)
        cells = (rows[:, None] * NPg + np.arange(NPg)[None, :]).reshape(-1)
        A[be, cells] = 1.0 / cells.size
        A[8 + be, NG + cells] = 1.0 / cells.size
        A[16 + be, OFF["K"] + rows] = 1.0 / 6.0
        A[24 + be, OFF["L"] + rows] = 1.0 / 6.0
    A[32] = A[8:16].mean(axis=0)
    for k in range(7):
        A[33 + k] = A[9 + k] - A[8 + k]
    return torch.as_tensor(A, dtype=F64, device=DEV)


def summary(x, H, P, xt):
    A = functionals()
    Cp = A @ torch.linalg.solve(H, A.T)
    C0 = A @ torch.linalg.solve(P, A.T)
    sd, sd0 = torch.sqrt(torch.diagonal(Cp)), torch.sqrt(torch.diagonal(C0))
    est, tru = A @ x, A @ xt
    corr = [float(Cp[i, 24 + i] / (sd[i] * sd[24 + i])) for i in range(8)]
    O = x[NG:2 * NG].reshape(NEg, NPg).cpu().numpy()
    Ot = xt[NG:2 * NG].reshape(NEg, NPg).cpu().numpy()
    cen = lambda a: a - a.mean(axis=1, keepdims=True)
    cO = float(np.corrcoef(cen(O).reshape(-1), cen(Ot).reshape(-1))[0, 1])
    n = lambda t: [float(v) for v in t.cpu().numpy()]
    return {"est": n(est), "truth": n(tru), "sd": n(sd), "prior_sd": n(sd0), "rho": n(sd / sd0), "pull": n((est - tru) / sd),
            "corr_scale_L": corr, "O_fine_corr_with_map": cO}


def stage_ka():
    t0 = time.time()
    out = {"label": "probe, sandbox", "KS0": {}, "KS1": {}}
    for res, line in (("Z", 1e-9), ("J", 1e-10)):
        B = Block2(res)
        ch = B.ch
        worst = 0.0
        with torch.no_grad():
            for sl in B.chunks():
                worst = max(worst, float(torch.max(torch.abs(ch.mass(ch.truth(sl, with_map=False), sl) - ch.m_off[sl]))))
        out["KS0"][res] = {"largest_difference_GeV": worst, "line": line, "pass": bool(worst < line), "pairs": ch.n, "rows": B.nrow, "groups": B.G}
        print("KS0 %s: %d pairs, %d rows, %d groups ; chain with the layer at B against the engine: largest difference %.2e GeV (line %.0e) -> %s   (%.0f s)"
              % (res, ch.n, B.nrow, B.G, worst, line, worst < line, time.time() - t0), flush=True)
        # KS1: autograd against central differences at a point away from zero
        xt = truth_vector(ch)
        x = 0.5 * xt
        st, Jr, Jm, Jv = B.stats_and_jac(x)
        J = torch.cat([Jr, Jm, Jv])
        pos = {"E": int(torch.argmax(torch.sum(Jr[:, :NG] ** 2, dim=0))), "O": NG + int(torch.argmax(torch.sum(Jr[:, NG:2 * NG] ** 2, dim=0))),
               "K": OFF["K"] + 20, "L": OFF["L"] + 20}
        worst1 = {}
        for name, i in pos.items():
            h = {"E": 2e-5, "O": 2e-5, "K": float(os.environ.get("NS_HK", "5e-4")), "L": 5e-5}[name]
            f = []
            for sgn in (1.0, -1.0):
                xx = x.clone()
                xx[i] += sgn * h
                s = B.stats(xx)
                f.append(torch.cat([s["mean"], s["mu"], s["v"]]))
            fd = (f[0] - f[1]) / (2 * h)
            worst1[name] = float(torch.max(torch.abs(fd - J[:, i])) / torch.max(torch.abs(J[:, i])))
        ok1 = all(v < 1e-4 for v in worst1.values())
        out["KS1"][res] = {"relative_difference": worst1, "pass": bool(ok1)}
        print("KS1 %s: autograd against central differences, largest difference over the column's largest element: %s -> %s   (%.0f s)"
              % (res, " ".join("%s %.1e" % kv for kv in worst1.items()), ok1, time.time() - t0), flush=True)
        del B, Jr, Jm, Jv, J
        torch.cuda.empty_cache()
    json.dump(out, open(os.path.join(HERE, "ns_ka%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def stage_world():
    t0 = time.time()
    blocks = [Block2("Z"), Block2("J")]
    xt = truth_vector(blocks[0].ch)
    log = lambda s: print(s, flush=True)
    out = {"label": "probe, sandbox; closed world S", "ell": ELL, "rows": {B.res: {"phi_rows": B.nrow, "groups": B.G} for B in blocks}, "replicas": {}}
    reps = [("no_noise", None)] + [("seed_%d" % (20261301 + k), 20261301 + k) for k in range(1 if SMOKE else 3)]
    for name, seed in reps:
        data = [B.pseudo(None if seed is None else seed + 17 * i) for i, B in enumerate(blocks)]
        zero = [B.chi2(B.stats(None), d) for B, d in zip(blocks, data)]
        x, parts, pr, H, P, n = solve(blocks, data, ELL, log=log)
        s = summary(x, H, P, xt)
        s.update({"chi2_zero_fields": zero, "chi2": parts, "prior_term": pr, "iterations": n})
        out["replicas"][name] = s
        print("%s: %d iterations ; chi2 [phi rows, group means, group variances] Z %s -> %s ; J/psi %s -> %s ; prior term %.1f   (%.0f s)"
              % (name, n, " ".join("%.0f" % v for v in zero[0]), " ".join("%.1f" % v for v in parts[0]),
                 " ".join("%.0f" % v for v in zero[1]), " ".join("%.1f" % v for v in parts[1]), pr, time.time() - t0), flush=True)
        for lab, a in (("scale", 0), ("d", 8), ("K", 16), ("L", 24)):
            print("   %-5s truth %s | est %s | rho %s" % (lab, " ".join("%+.2e" % v for v in s["truth"][a:a + 8]), " ".join("%+.2e" % v for v in s["est"][a:a + 8]),
                                                       " ".join("%.2f" % v for v in s["rho"][a:a + 8])))
        print("   common d: rho %.3f ; differences of d: rho %s ; corr(scale, L) %s ; O against the map %.3f"
              % (s["rho"][32], " ".join("%.2f" % v for v in s["rho"][33:40]), " ".join("%+.2f" % v for v in s["corr_scale_L"]), s["O_fine_corr_with_map"]), flush=True)
        del H, P
        torch.cuda.empty_cache()
    R = out["replicas"]
    noisy = [R[k] for k in R if k != "no_noise"]
    if noisy:
        rms = lambda a: float(np.sqrt(np.mean(np.square([v for r in noisy for v in r["pull"][a:a + 8]]))))
        r0 = noisy[0]["rho"]
        nn = R["no_noise"]
        out["pull_rms"] = {"scale": rms(0), "d": rms(8), "K": rms(16), "L": rms(24)}
        out["tests"] = {"KS2": bool(all(sum(nn["chi2"][i][1:]) < 0.01 * sum(nn["chi2_zero_fields"][i][1:]) for i in range(2))),
                        "WS1": bool(0.7 <= out["pull_rms"]["scale"] <= 1.3),
                        "WS2": bool(all(v < 0.316 for v in r0[16:24]) and 0.7 <= out["pull_rms"]["K"] <= 1.3),
                        "WS3": bool(sum(0.316 <= v <= 0.949 for v in r0[24:32]) >= 6),
                        "WS4": bool(r0[32] > 0.949), "WS4b": bool(sum(v < 0.316 for v in r0[33:40]) >= 5),
                        "WS5": bool(all(v > 0.8 for v in noisy[0]["corr_scale_L"])),
                        "WS6": bool(all(r["O_fine_corr_with_map"] > 0.88 for r in noisy))}
        print("pull rms over the noise replicas:", {k: round(v, 2) for k, v in out["pull_rms"].items()})
        print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "ns_world%s.json" % TAG), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    {"ka": stage_ka, "world": stage_world}[STAGE]()
