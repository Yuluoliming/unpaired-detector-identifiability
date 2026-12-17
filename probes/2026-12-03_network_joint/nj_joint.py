# -*- coding: utf-8 -*-
"""The two fields trained on Z rows and J/psi rows TOGETHER; fine grid, Gauss-Newton through the chain (probe; GPU).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted; the data readings are not results.

Ziqing 2026-12-03: "J/psi and Z train the network / the fit together, then interpolate to Upsilon(1S) and psi(2S)".
The fields E (charge-even) and O (charge-odd, times pT/45) of probes/2026-12-03_network_chain were trained on Z rows
only.  Here a second block of rows, J/psi (nj_data.py, nj_extract.py), enters the same loss with the same fields:
    chi2 = sum over the Z rows + sum over the J/psi rows,   one free offset per (eta+, eta-, delta-phi) group in each,
    priors as before (bin averages + smoothness with correlation length ELL).
What J/psi can add: its rows are ten times more precise in relative mass than a Z row, so it should fix E; its two
muons are close in direction and have opposite charge, so O largely cancels in a J/psi mass.  And the two resonances
together span muon pT from 8 to 60 GeV, which tests the factor pT/45 written into the term table.

Stages (NJ_STAGE):
  ka      KJ0  the J/psi chain: no fields -> the engine's mass (largest difference below 1e-9 GeV); O = the
               simulated map -> the engine's mass with the map on (rms below 2e-7 GeV, no pair above 4e-6 GeV:
               the Z lines scaled by the mass)
          KJ1  the Z block alone through THIS code, all the data, ELL 0.176777: chi2 within 0.5 of
               nc_gn_honest_data.json's 3,569.04 and O correlated above 0.99999 with its field
  worldm  closed world: truth O = the simulated map, E = 0, for both resonances; noise of the data's size.
          Z alone against Z + J/psi at three ELLs.
  data    (a) the J/psi rows against no fields, against the Z-ONLY fields (no refit), against the joint fields
          (b) the strength chosen as nc_gn_honest.py does (model in two halves, data 8:2 rotated five times)
          (c) all pairs, all data at that ELL: joint against Z alone
          (d) the power p of the factor (pT/45)^p of O, profiled: p = 0.6, 0.8, 1.0, 1.2, 1.4
Written before the runs (2026-12-03; probability):
  W1 (0.6)  world M: adding J/psi does not lower O's fine-grid correlation with the truth by more than 0.002.
  W2 (0.6)  world M, joint: truth-minus-estimate of E's 96 bin averages, in posterior errors, has width 0.7 to 1.3.
  W3 (0.5)  world M: the posterior error of E's bin averages shrinks by more than a factor 2 when J/psi is added.
  PJ1 (0.6) data: the Z-only fields, applied to the J/psi rows without refitting, lower their chi2.
  PJ2 (0.5) data: the profiled power is between 0.8 and 1.2 and chi2(0.6) - chi2(1.0) > 4.
  PJ3 (0.6) data: the joint O correlates above 0.99 with the Z-only O (fine grid, phi-mean of each eta row removed).
  PJ4 (0.5) data: E's bin averages, in posterior errors, are more than 2 in rms in the joint fit (1.27 with Z alone).
Added after the data stage (each with its own lines in its docstring, written before its run):
  powerka   the power profile in world M, one noise replica (KP1, KP2)
  powerka2  the same without noise and on four more replicas (KP3, KP4)
  window    the joint fit with a narrower J/psi window, 3.00-3.20 (KW1 to KW3)
usage: NJ_STAGE=ka|worldm|data|powerka|powerka2|window python -B nj_joint.py   (NC_SMOKE=1: the small pools, wiring only)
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
CHAIN = os.path.join(PROBES, "2026-12-03_network_chain")
sys.path.insert(0, CHAIN)
os.environ.setdefault("NC_STAGE", "ka")
import nc_gn as GN  # noqa: E402  (tiers_of, print_tiers, centred, corr_centred; CF.priors)

R, C, T, CF = GN.R, GN.C, GN.T, GN.CF
DEV, F64, NG, NEg, NPg = GN.DEV, GN.F64, GN.NG, GN.NEg, GN.NPg
NBIN = C.NBIN
STAGE = os.environ.get("NJ_STAGE", "ka")
SMOKE = R.SMOKE
TAG = "_smoke" if SMOKE else ""
CD = "D:/otus_program_data/probe_cache/phi_network_2026-12-03"
RES = {"Z": dict(m0=91.1876, lo=81.0, hi=101.0, tau=0.25, cache=CD + ("/z_chain_smoke.npz" if SMOKE else "/z_chain_s1.npz"),
                 data=os.path.join(CHAIN, "nc_data_Z.npz"), wi=None),
       "J": dict(m0=3.0969, lo=2.95, hi=3.25, tau=0.00375, cache=CD + "/j_chain%s.npz" % TAG, data=os.path.join(HERE, "nj_data_J.npz"), wi=0),
       "Jc": dict(m0=3.0969, lo=3.00, hi=3.20, tau=0.0025, cache=CD + "/j_chain%s.npz" % TAG, data=os.path.join(HERE, "nj_data_J.npz"), wi=1)}
CHUNK = 1_500_000
ELL_Z = 0.176777
SCALE = torch.cat([torch.full((NG,), 2e-3, dtype=F64, device=DEV),
                   torch.as_tensor(np.repeat(np.where(np.abs(CF.ETA_C) < 1.2, 2e-3, 8e-3), NPg), dtype=F64, device=DEV)])


class Block:
    """One resonance: the chain, its valid rows and offset groups, row means and their Jacobian w.r.t. the cells."""

    def __init__(self, res, pair_stride=1, pair_offset=0, power=1.0):
        cfg = RES[res]
        self.res, self.m0, self.lo, self.hi, self.tau = res, cfg["m0"], cfg["lo"], cfg["hi"], cfg["tau"]
        ch = C.Chain(cfg["cache"], pair_stride=pair_stride, pair_offset=pair_offset)
        self.ch = ch
        if power != 1.0:
            for s in "pn":
                fo = getattr(ch, "fo_" + s)
                setattr(ch, "fo_" + s, torch.sign(fo) * fo.abs() ** power)
        d = np.load(cfg["data"])["sums"]
        self.dfold = d if cfg["wi"] is None else d[cfg["wi"]]
        cell = lambda e, p: (torch.clamp(((e.double() + 2.4) * (48 / 4.8)).to(torch.int64), 0, 47) * 96
                             + torch.clamp(((p.double() + np.pi) * (96 / (2.0 * np.pi))).to(torch.int64), 0, 95))
        self.cp, self.cn = cell(ch.eta_p, ch.phi_p), cell(ch.eta_n, ch.phi_n)
        s0d, mean_d, var_d = C.data_rows(self.dfold.sum(axis=0))
        s0, mean, var, w2 = self.model_moments(None)
        neff = (s0 ** 2 / torch.clamp(w2, min=1e-300)).cpu().numpy()
        ok = (s0d >= 100) & (neff >= 100) & np.isfinite(var_d) & (var_d > 0)
        self.bins = np.flatnonzero(ok)
        self.nrow = int(self.bins.size)
        self.tb = torch.as_tensor(self.bins, device=DEV)
        g, self.G = C.groups_of(self.bins)
        self.grp = torch.as_tensor(g, device=DEV)
        lut = torch.full((NBIN,), -1, dtype=torch.int64, device=DEV)
        lut[self.tb] = torch.arange(self.nrow, device=DEV)
        self.rid = lut[ch.bin]
        self.var_d, self.var_m = var_d[ok], var.cpu().numpy()[ok]
        self.s0d, self.s0d_all = s0d[ok], float(s0d.sum())

    def chunks(self):
        return [slice(a, min(a + CHUNK, self.ch.n)) for a in range(0, self.ch.n, CHUNK)]

    def soft(self, m):
        return torch.sigmoid((m - self.lo) / self.tau) * torch.sigmoid((self.hi - m) / self.tau)

    def mass(self, x, sl, truth=False):
        ch = self.ch
        if truth:
            return ch.mass(None, ch.truth_p[sl], None, ch.truth_n[sl], sl=sl)
        if x is None:
            return ch.mass(sl=sl)
        E, O = x[:NG], x[NG:]
        cp, cn = self.cp[sl], self.cn[sl]
        return ch.mass(E[cp], O[cp], E[cn], O[cn], sl=sl)

    def row_sums(self, x, truth=False):
        ch = self.ch
        s0 = torch.zeros(NBIN, dtype=F64, device=DEV)
        s1 = torch.zeros(NBIN, dtype=F64, device=DEV)
        with torch.no_grad():
            for sl in self.chunks():
                m = self.mass(x, sl, truth)
                ws = ch.w[sl] * self.soft(m)
                s0.index_add_(0, ch.bin[sl], ws)
                s1.index_add_(0, ch.bin[sl], ws * (m - self.m0))
        return s0, s1

    def model_moments(self, x, truth=False):
        """sum ws, mean, variance of the mean, sum ws^2 -- per bin, in chunks."""
        ch = self.ch
        s0, s1 = self.row_sums(x, truth)
        mean = s1 / torch.clamp(s0, min=1e-30)
        v = torch.zeros(NBIN, dtype=F64, device=DEV)
        w2 = torch.zeros(NBIN, dtype=F64, device=DEV)
        with torch.no_grad():
            for sl in self.chunks():
                m = self.mass(x, sl, truth)
                ws = ch.w[sl] * self.soft(m)
                b = ch.bin[sl]
                v.index_add_(0, b, ws * ws * ((m - self.m0) - mean[b]) ** 2)
                w2.index_add_(0, b, ws * ws)
        return s0, mean, v / torch.clamp(s0, min=1e-30) ** 2, w2

    def rows(self, x, truth=False):
        s0, s1 = self.row_sums(x, truth)
        return (s1 / torch.clamp(s0, min=1e-30))[self.tb]

    def rows_and_jac(self, x):
        ch = self.ch
        E, O = x[:NG], x[NG:]
        s0, s1 = self.row_sums(x)
        s0c = torch.clamp(s0, min=1e-30)
        mean_all = s1 / s0c
        J = torch.zeros((self.nrow, 2 * NG), dtype=F64, device=DEV)
        for sl in self.chunks():
            cp, cn, b = self.cp[sl], self.cn[sl], ch.bin[sl]
            leaves = [t.detach().clone().requires_grad_(True) for t in (E[cp], O[cp], E[cn], O[cn])]
            m = ch.mass(*leaves, sl=sl)
            scal = torch.sum(ch.w[sl] * self.soft(m) * ((m - self.m0) - mean_all[b]) / s0c[b])
            g = torch.autograd.grad(scal, leaves)
            rid = self.rid[sl]
            ok = rid >= 0
            r = rid[ok]
            for gi, cell, off in ((g[0], cp, 0), (g[1], cp, NG), (g[2], cn, 0), (g[3], cn, NG)):
                J.index_put_((r, cell[ok] + off), gi[ok], accumulate=True)
        return mean_all[self.tb], J

    def white(self, V, w):
        V2 = V if V.dim() == 2 else V[:, None]
        sw = torch.zeros(self.G, dtype=F64, device=DEV).index_add_(0, self.grp, w)
        m = torch.zeros((self.G, V2.shape[1]), dtype=F64, device=DEV).index_add_(0, self.grp, w[:, None] * V2) / torch.clamp(sw, min=1e-300)[:, None]
        out = (V2 - m[self.grp]) * torch.sqrt(w)[:, None]
        return out if V.dim() == 2 else out[:, 0]

    def chi2(self, pred, y, w):
        return float(torch.sum(self.white(y - pred, w) ** 2))

    def weights(self, var_d):
        return torch.as_tensor(1.0 / (var_d + self.var_m), device=DEV, dtype=F64)

    def data(self, folds=None):
        """(row means, weights) of the data in the given folds (all ten when None)."""
        s0f, mean_f, var_f = C.data_rows(self.dfold.sum(axis=0)[self.bins])
        if folds is None:
            return torch.as_tensor(mean_f, device=DEV), self.weights(var_f)
        s0, mean, _ = C.data_rows(self.dfold[list(folds)].sum(axis=0)[self.bins])
        with np.errstate(divide="ignore", invalid="ignore"):
            var = var_f * s0f / s0
        ok = (s0 >= 10) & np.isfinite(mean)
        return torch.as_tensor(np.where(ok, mean, 0.0), device=DEV), self.weights(np.where(ok, var, np.inf))

    def dof(self, w):
        ok = w > 0
        return int(ok.sum()) - int(torch.unique(self.grp[ok]).numel())


def prior(ell):
    Pb, Ps = CF.priors(ell)
    return torch.as_tensor(Pb + Ps, dtype=F64, device=DEV)


def solve(blocks, ys, ws, ell, x0=None, iters=8, tol=1e-3):
    """Gauss-Newton on the fine grid for the sum of the blocks' chi2 plus the priors.
    -> x, [chi2 per block], prior term, H on the CPU, iterations."""
    P = prior(ell)
    x = torch.zeros(2 * NG, dtype=F64, device=DEV) if x0 is None else x0.clone()
    H = None
    for it in range(iters):
        H = P.clone()
        g = -(P @ x)
        for B, y, w in zip(blocks, ys, ws):
            f, J = B.rows_and_jac(x)
            Jw, rw = B.white(J, w), B.white(y - f, w)
            H += Jw.T @ Jw
            g += Jw.T @ rw
            del J, Jw
        dx = torch.linalg.solve(H, g)
        x = x + dx
        if float(torch.max(torch.abs(dx) / SCALE)) < tol:
            break
    chis = [B.chi2(B.rows(x), y, w) for B, y, w in zip(blocks, ys, ws)]
    pr = float(x @ (P @ x))
    Hc = H.cpu()
    del H, P
    torch.cuda.empty_cache()
    return x, chis, pr, Hc, it + 1


def fields(x):
    return x[:NG].reshape(NEg, NPg).cpu().numpy(), x[NG:].reshape(NEg, NPg).cpu().numpy()


def bin_sig(F, sd_bin):
    b = GN.centred(T.binned_of(F)) / sd_bin
    return float(np.sqrt(np.mean(b ** 2))), float(np.abs(b).max())


def stage_ka():
    t0 = time.time()
    BJ = Block("J")
    ch = BJ.ch
    with torch.no_grad():
        d0 = torch.cat([(BJ.mass(None, sl) - ch.m_off[sl]).abs() for sl in BJ.chunks()])
        d1 = torch.cat([BJ.mass(None, sl, truth=True) - ch.m_on[sl] for sl in BJ.chunks()])
    k0a, k0b, k0c = float(d0.max()), float(torch.sqrt(torch.mean(d1 ** 2))), float(d1.abs().max())
    out = {"J_pairs": ch.n, "J_rows": BJ.nrow, "J_groups": BJ.G, "J_var_m_over_var_d_median": float(np.median(BJ.var_m / BJ.var_d)),
           "J_share_of_data_pairs": float(BJ.s0d.sum() / BJ.s0d_all), "KJ0_no_fields_max_GeV": k0a, "KJ0_map_rms_GeV": k0b, "KJ0_map_max_GeV": k0c}
    print("J/psi chain: %d pairs, %d rows in %d groups (%.1f%% of the data's pairs), var_m / var_d median %.2f"
          % (ch.n, BJ.nrow, BJ.G, 100 * out["J_share_of_data_pairs"], out["J_var_m_over_var_d_median"]), flush=True)
    print("KJ0  no fields %.2e GeV ; with the map: rms %.2e GeV, largest %.2e GeV" % (k0a, k0b, k0c), flush=True)
    del BJ, ch, d0, d1
    torch.cuda.empty_cache()
    BZ = Block("Z")
    y, w = BZ.data()
    x, chis, pr, H, nit = solve([BZ], [y], [w], ELL_Z)
    tests = {"KJ0": bool(k0a < 1e-9 and k0b < 2e-7 and k0c < 4e-6)}
    out.update({"Z_rows": BZ.nrow, "KJ1_chi2": chis[0], "KJ1_iterations": nit})
    if not SMOKE:
        ref = json.load(open(os.path.join(CHAIN, "nc_gn_honest_data.json"), encoding="utf-8"))["all_data"]
        rf = np.load(os.path.join(CHAIN, "nc_gn_honest_data.npz"))
        c = GN.corr_centred(fields(x)[1], rf["O"])
        out.update({"KJ1_ref_chi2": ref["chi2"], "KJ1_O_corr": c[0], "KJ1_O_diff": c[1]})
        tests["KJ1"] = bool(abs(chis[0] - ref["chi2"]) < 0.5 and c[0] > 0.99999)
        print("KJ1  Z alone through this code: chi2 %.2f (reference %.2f), O against the reference: correlation %.6f, difference %.1e of the rms ; %d iterations"
              % (chis[0], ref["chi2"], c[0], c[1], nit), flush=True)
    out["tests"] = tests
    print(tests, " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "nj_ka%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def stage_worldm():
    t0 = time.time()
    BZ, BJ = Block("Z"), Block("J")
    cmap = BZ.ch.cmap.cpu().numpy()
    ys_a, ys_b, ws = [], [], []
    for B, sa, sb in ((BZ, 20261250, 20261251), (BJ, 20261262, 20261263)):
        yt = B.rows(None, truth=True)
        sig = np.sqrt(B.var_d + B.var_m)
        ys_a.append(yt + torch.as_tensor(np.random.default_rng(sa).standard_normal(B.nrow) * sig, device=DEV))
        ys_b.append(yt + torch.as_tensor(np.random.default_rng(sb).standard_normal(B.nrow) * sig, device=DEV))
        ws.append(B.weights(B.var_d))
    out = {"label": "probe, sandbox; closed world", "rows": {"Z": BZ.nrow, "J": BJ.nrow}, "ells": {}}
    keep = {}
    for ell in ((0.176777,) if SMOKE else (0.25, 0.176777, 0.125)):
        rec = {}
        for name, bl, ya, yb, w in (("Z", [BZ], ys_a[:1], ys_b[:1], ws[:1]), ("ZJ", [BZ, BJ], ys_a, ys_b, ws)):
            x, chis, pr, H, nit = solve(bl, ya, w, ell)
            E, O = fields(x)
            val = [B.chi2(B.rows(x), y, wi) for B, y, wi in zip(bl, yb, w)]
            rec[name] = {"train": chis, "val": val, "iterations": nit, "corr_fine": T.corr(O, cmap)[0], "corr_binned": T.corr(T.binned_of(O), T.binned_of(cmap))[0],
                         "E_over_O": R.e_over_o(E, O)}
            keep[(ell, name)] = (x, H)
            print("  ELL %-8.4g %-2s train %s held-out %s | O against the truth: fine %.4f, 8 x 12 %.4f | rms(E)/rms(O) %.3f   (%.0f s)"
                  % (ell, name, " ".join("%.1f" % v for v in chis), " ".join("%.1f" % v for v in val), rec[name]["corr_fine"], rec[name]["corr_binned"],
                     rec[name]["E_over_O"], time.time() - t0), flush=True)
        out["ells"]["%.6g" % ell] = rec
    ell = 0.176777
    P = prior(ell)
    post = {}
    for name in ("Z", "ZJ"):
        x, H = keep[(ell, name)]
        tiers, kp = GN.tiers_of(H, P.clone())
        E, O = fields(x)
        pe = GN.centred(T.binned_of(E)) / kp["sd_bin_E"]
        po = (GN.centred(T.binned_of(O)) - GN.centred(T.binned_of(cmap))) / kp["sd_bin_O"]
        post[name] = {"E_bin_error_median": float(np.median(kp["sd_bin_E"])), "O_bin_error_median": float(np.median(kp["sd_bin_O"])),
                      "E_pull_width": float(pe.std()), "O_pull_width": float(po.std()), "tiers_E_bins": tiers["E"]["bins"], "tiers_O_bins": tiers["O"]["bins"]}
        print("  ELL %g, %-2s: bin error of E %.2e, of O %.2e ; truth minus estimate in posterior errors: E %.2f, O %.2f ; tiers of the bin averages: E %s, O %s"
              % (ell, name, post[name]["E_bin_error_median"], post[name]["O_bin_error_median"], post[name]["E_pull_width"], post[name]["O_pull_width"],
                 tiers["E"]["bins"], tiers["O"]["bins"]), flush=True)
    out["posterior_at_0.176777"] = post
    r = out["ells"]["0.176777"]
    out["tests"] = {"W1": bool(r["ZJ"]["corr_fine"] > r["Z"]["corr_fine"] - 0.002), "W2": bool(0.7 < post["ZJ"]["E_pull_width"] < 1.3),
                    "W3": bool(post["Z"]["E_bin_error_median"] / post["ZJ"]["E_bin_error_median"] > 2.0)}
    print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "nj_worldm%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def stage_data():
    t0 = time.time()
    out = {"label": "probe, sandbox; real data, not a result"}
    zero = torch.zeros(2 * NG, dtype=F64, device=DEV)
    # ---- (b) the strength, chosen with model pairs the training did not use
    ells = tuple(0.5 / np.sqrt(2.0) ** k for k in range(7))
    rotations = [(8, 9), (0, 1), (2, 3), (4, 5), (6, 7)]
    if SMOKE:
        ells, rotations = ells[3:5], rotations[:1]
    tr = {r: Block(r, 2, 0) for r in ("Z", "J")}
    sc = {r: Block(r, 2, 1) for r in ("Z", "J")}
    scan = {}
    prev = {}
    for e in ells:
        hz, hj = [], []
        for k, ho in enumerate(rotations):
            trf = [f for f in range(10) if f not in ho]
            dA = [tr[r].data(trf) for r in ("Z", "J")]
            x, chis, pr, H, nit = solve([tr["Z"], tr["J"]], [d[0] for d in dA], [d[1] for d in dA], e, x0=prev.get(k))
            prev[k] = x
            del H
            for r, acc in (("Z", hz), ("J", hj)):
                yB, wB = sc[r].data(ho)
                acc.append(sc[r].chi2(sc[r].rows(x), yB, wB))
        scan["%.6g" % e] = {"honest_Z": hz, "honest_J": hj, "honest_sum": float(np.sum(hz) + np.sum(hj))}
        print("  ELL %-8.4g held-out chi2 against the other half of the model, summed over %d rotations: Z %.1f + J/psi %.1f = %.1f   (%.0f s)"
              % (e, len(rotations), np.sum(hz), np.sum(hj), scan["%.6g" % e]["honest_sum"], time.time() - t0), flush=True)
    best = float(min(scan, key=lambda k: scan[k]["honest_sum"]))
    best_z = float(min(scan, key=lambda k: float(np.sum(scan[k]["honest_Z"]))))
    best_j = float(min(scan, key=lambda k: float(np.sum(scan[k]["honest_J"]))))
    out.update({"scan": scan, "best_ell": best, "best_ell_by_Z_rows": best_z, "best_ell_by_J_rows": best_j})
    print("smallest held-out chi2 at ELL %.4g (Z rows alone: %.4g ; J/psi rows alone: %.4g)" % (best, best_z, best_j), flush=True)
    del tr, sc, prev
    torch.cuda.empty_cache()

    # ---- (a), (c): all pairs, all data
    BZ, BJ = Block("Z"), Block("J")
    (yz, wz), (yj, wj) = BZ.data(), BJ.data()
    out["rows"] = {"Z": BZ.nrow, "J": BJ.nrow, "Z_dof": BZ.dof(wz), "J_dof": BJ.dof(wj), "J_var_m_over_var_d_median": float(np.median(BJ.var_m / BJ.var_d))}
    xz, chz, prz, Hz, nz = solve([BZ], [yz], [wz], best)
    xj, chj, prj, Hj, njt = solve([BZ, BJ], [yz, yj], [wz, wj], best)
    j_null, j_zonly = BJ.chi2(BJ.rows(zero), yj, wj), BJ.chi2(BJ.rows(xz), yj, wj)
    z_null = BZ.chi2(BZ.rows(zero), yz, wz)
    Ez, Oz = fields(xz)
    Ej, Oj = fields(xj)
    P = prior(best)
    tz, kz = GN.tiers_of(Hz, P.clone())
    tj, kj = GN.tiers_of(Hj, P.clone())
    cO, cE = GN.corr_centred(Oj, Oz), GN.corr_centred(Ej, Ez)
    out["all_data"] = {"ell": best, "Z_rows_chi2": {"no_fields": z_null, "Z_only_fields": chz[0], "joint_fields": chj[0]},
                       "J_rows_chi2": {"no_fields": j_null, "Z_only_fields": j_zonly, "joint_fields": chj[1]},
                       "O_joint_against_Z_only": {"corr": cO[0], "rms_diff_over_rms": cO[1]}, "E_joint_against_Z_only": {"corr": cE[0], "rms_diff_over_rms": cE[1]},
                       "E_bins_in_errors": {"Z_only": bin_sig(Ez, kz["sd_bin_E"]), "joint": bin_sig(Ej, kj["sd_bin_E"])},
                       "O_bins_in_errors": {"Z_only": bin_sig(Oz, kz["sd_bin_O"]), "joint": bin_sig(Oj, kj["sd_bin_O"])},
                       "E_bin_error_median": {"Z_only": float(np.median(kz["sd_bin_E"])), "joint": float(np.median(kj["sd_bin_E"]))},
                       "O_bin_error_median": {"Z_only": float(np.median(kz["sd_bin_O"])), "joint": float(np.median(kj["sd_bin_O"]))},
                       "rms_E": {"Z_only": float(np.sqrt(np.mean(GN.centred(Ez) ** 2))), "joint": float(np.sqrt(np.mean(GN.centred(Ej) ** 2)))},
                       "rms_O": {"Z_only": float(np.sqrt(np.mean(GN.centred(Oz) ** 2))), "joint": float(np.sqrt(np.mean(GN.centred(Oj) ** 2)))},
                       "tiers": {"Z_only": tz, "joint": tj}, "iterations": {"Z_only": nz, "joint": njt}}
    a = out["all_data"]
    print("all pairs, all data, ELL %.4g.  Rows %d (Z, dof %d) + %d (J/psi, dof %d); J/psi var_m / var_d median %.2f" % (best, BZ.nrow, out["rows"]["Z_dof"], BJ.nrow, out["rows"]["J_dof"], out["rows"]["J_var_m_over_var_d_median"]))
    print("  Z rows:     chi2 %.1f with no fields, %.1f with the Z-only fields, %.1f with the joint fields" % (z_null, chz[0], chj[0]))
    print("  J/psi rows: chi2 %.1f with no fields, %.1f with the Z-only fields (no refit), %.1f with the joint fields" % (j_null, j_zonly, chj[1]))
    print("  joint against Z-only: O correlation %.4f (difference %.3f of the rms) ; E correlation %.3f (difference %.2f)" % (cO[0], cO[1], cE[0], cE[1]))
    print("  E's bin averages in posterior errors (rms, largest): Z only %.2f, %.1f ; joint %.2f, %.1f.  Bin error of E: %.2e -> %.2e ; rms of E: %.2e -> %.2e"
          % (*a["E_bins_in_errors"]["Z_only"], *a["E_bins_in_errors"]["joint"], a["E_bin_error_median"]["Z_only"], a["E_bin_error_median"]["joint"], a["rms_E"]["Z_only"], a["rms_E"]["joint"]))
    GN.print_tiers("joint, ELL %.4g" % best, tj)
    np.savez(os.path.join(HERE, "nj_joint_data%s.npz" % TAG), E=Ej, O=Oj, E_Z_only=Ez, O_Z_only=Oz, **{"joint_" + k: v for k, v in kj.items()}, **{"zonly_" + k: v for k, v in kz.items()})
    del Hz, Hj, P
    torch.cuda.empty_cache()

    # ---- (d) the power of pT in the charge-odd term, profiled
    prof = {}
    del BZ, BJ
    torch.cuda.empty_cache()
    for p in ((1.0, 1.3) if SMOKE else (0.6, 0.8, 1.0, 1.2, 1.4)):
        bz, bj = Block("Z", power=p), Block("J", power=p)
        (yz, wz), (yj, wj) = bz.data(), bj.data()
        x1, c1, p1, H1, n1 = solve([bz], [yz], [wz], best)
        del H1
        x2, c2, p2, H2, n2 = solve([bz, bj], [yz, yj], [wz, wj], best)
        del H2
        prof["%.1f" % p] = {"Z_only": c1[0] + p1, "joint": c2[0] + c2[1] + p2, "joint_Z": c2[0], "joint_J": c2[1]}
        print("  power %.1f: chi2 + prior term: Z only %.1f ; joint %.1f (Z rows %.1f, J/psi rows %.1f)   (%.0f s)" % (p, c1[0] + p1, c2[0] + c2[1] + p2, c2[0], c2[1], time.time() - t0), flush=True)
        del bz, bj
        torch.cuda.empty_cache()
    out["power_profile"] = prof
    ps = np.array([float(k) for k in prof])
    fit = {}
    for key in ("Z_only", "joint"):
        v = np.array([prof[k][key] for k in prof])
        if ps.size >= 3:
            c2_, c1_, c0_ = np.polyfit(ps, v, 2)
            fit[key] = {"p_hat": float(-c1_ / (2 * c2_)), "sigma": float(1.0 / np.sqrt(c2_)) if c2_ > 0 else None, "curvature": float(c2_)}
            print("  profiled power, %s: %.3f +- %s" % (key, fit[key]["p_hat"], "%.3f" % fit[key]["sigma"] if fit[key]["sigma"] else "undefined"))
    out["power_fit"] = fit
    if not SMOKE:
        out["tests"] = {"PJ1": bool(j_zonly < j_null),
                        "PJ2": bool(0.8 < fit["joint"]["p_hat"] < 1.2 and prof["0.6"]["joint"] - prof["1.0"]["joint"] > 4.0),
                        "PJ3": bool(cO[0] > 0.99), "PJ4": bool(a["E_bins_in_errors"]["joint"][0] > 2.0)}
        print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "nj_data_run%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def stage_powerka():
    """Known answer for the power profile, added after the data stage gave p = 1.235 +- 0.063 (Z rows) and
    1.167 +- 0.058 (Z and J/psi): in world M the truth is exactly p = 1 (the kernel's map times pT/45).  The same
    profile on world-M pseudo-rows (noise of the data's size, seeds as in stage_worldm) must return p = 1.
    Written before the run (2026-12-03; probability):
      KP1 (0.7)  the profiled power is within 2 of its own errors of 1, for Z alone and for Z + J/psi.
      KP2 (0.6)  its error is within a factor 1.5 of the data's (0.063 and 0.058): the profile is as sharp there.
    """
    t0 = time.time()
    ell = 0.25 if not SMOKE else 0.176777
    ys = {}
    for r, sa in (("Z", 20261250), ("J", 20261262)):
        B = Block(r)
        yt = B.rows(None, truth=True)
        ys[r] = (yt + torch.as_tensor(np.random.default_rng(sa).standard_normal(B.nrow) * np.sqrt(B.var_d + B.var_m), device=DEV), B.weights(B.var_d))
        del B
        torch.cuda.empty_cache()
    prof = {}
    for p in ((1.0, 1.3) if SMOKE else (0.6, 0.8, 1.0, 1.2, 1.4)):
        bz, bj = Block("Z", power=p), Block("J", power=p)
        x1, c1, p1, H1, n1 = solve([bz], [ys["Z"][0]], [ys["Z"][1]], ell)
        del H1
        x2, c2, p2, H2, n2 = solve([bz, bj], [ys["Z"][0], ys["J"][0]], [ys["Z"][1], ys["J"][1]], ell)
        del H2
        prof["%.1f" % p] = {"Z_only": c1[0] + p1, "joint": c2[0] + c2[1] + p2, "joint_Z": c2[0], "joint_J": c2[1]}
        print("  world M, power %.1f: chi2 + prior term: Z only %.1f ; joint %.1f (Z rows %.1f, J/psi rows %.1f)   (%.0f s)"
              % (p, c1[0] + p1, c2[0] + c2[1] + p2, c2[0], c2[1], time.time() - t0), flush=True)
        del bz, bj
        torch.cuda.empty_cache()
    out = {"label": "probe, sandbox; closed world", "ell": ell, "truth_power": 1.0, "profile": prof, "fit": {}}
    ps = np.array([float(k) for k in prof])
    if ps.size >= 3:
        for key, ref in (("Z_only", 0.063), ("joint", 0.058)):
            v = np.array([prof[k][key] for k in prof])
            c2_, c1_, c0_ = np.polyfit(ps, v, 2)
            out["fit"][key] = {"p_hat": float(-c1_ / (2 * c2_)), "sigma": float(1.0 / np.sqrt(c2_)) if c2_ > 0 else None, "sigma_on_data": ref}
            print("  world M, profiled power, %s: %.3f +- %.3f (truth 1; on the data the error was %.3f)" % (key, out["fit"][key]["p_hat"], out["fit"][key]["sigma"], ref))
        f = out["fit"]
        out["tests"] = {"KP1": bool(all(abs(f[k]["p_hat"] - 1.0) < 2 * f[k]["sigma"] for k in f)),
                        "KP2": bool(all(1 / 1.5 < f[k]["sigma"] / f[k]["sigma_on_data"] < 1.5 for k in f))}
        print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "nj_powerka%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def stage_powerka2():
    """Follow-up to stage_powerka, whose one replica read LOW: 0.922 +- 0.054 (Z rows) and 0.885 +- 0.051 (Z and
    J/psi) for a truth of 1; KP1 was not met.  Bias of the profile, or one fluctuation?  Here the same profile on
    world-M rows WITHOUT noise (what the method does to an exact p = 1) and on four more noise replicas
    (seeds 20261270+k for Z, 20261280+k for J/psi), all worlds sharing the blocks built for each power.
    A candidate mechanism, noted before the run: the profile is of the in-sample chi2, and a smaller p gives the
    charge-odd field more leverage on the low-pT rows, hence more room to fit their noise; that pulls the minimum
    down only when there is noise.
    Written before the run (2026-12-03; probability):
      KP3 (0.5)  without noise the profiled power is within 0.03 of 1, for Z alone and for Z + J/psi.
      KP4 (0.6)  the mean over the five noisy replicas (the first one included) is below 1 by more than two of its
                 standard errors, for Z + J/psi: the low reading is a bias of the in-sample profile.
    """
    t0 = time.time()
    ell = 0.25 if not SMOKE else 0.176777
    worlds = [("no_noise", None, None)] + [("seed_%d" % k, 20261270 + k, 20261280 + k) for k in range(1 if SMOKE else 4)]
    ys = {w[0]: {} for w in worlds}
    for r in ("Z", "J"):
        B = Block(r)
        yt = B.rows(None, truth=True)
        sig = np.sqrt(B.var_d + B.var_m)
        for name, sz, sj in worlds:
            seed = sz if r == "Z" else sj
            ys[name][r] = (yt if seed is None else yt + torch.as_tensor(np.random.default_rng(seed).standard_normal(B.nrow) * sig, device=DEV), B.weights(B.var_d))
        del B
        torch.cuda.empty_cache()
    powers = (0.8, 1.0, 1.2) if SMOKE else (0.6, 0.8, 1.0, 1.2, 1.4)
    prof = {w[0]: {} for w in worlds}
    for p in powers:
        bz, bj = Block("Z", power=p), Block("J", power=p)
        for name, _, _ in worlds:
            yz, wz = ys[name]["Z"]
            yj, wj = ys[name]["J"]
            x1, c1, p1, H1, n1 = solve([bz], [yz], [wz], ell)
            del H1
            x2, c2, p2, H2, n2 = solve([bz, bj], [yz, yj], [wz, wj], ell)
            del H2
            prof[name]["%.1f" % p] = {"Z_only": c1[0] + p1, "joint": c2[0] + c2[1] + p2, "Z_only_chi2": c1[0], "joint_Z": c2[0], "joint_J": c2[1]}
        print("  power %.1f done: %s   (%.0f s)" % (p, " ; ".join("%s %.1f / %.1f" % (n, prof[n]["%.1f" % p]["Z_only"], prof[n]["%.1f" % p]["joint"]) for n, _, _ in worlds),
                                               time.time() - t0), flush=True)
        del bz, bj
        torch.cuda.empty_cache()
    ps = np.array(powers, float)
    fit = {}
    for name, _, _ in worlds:
        fit[name] = {}
        for key in ("Z_only", "joint"):
            v = np.array([prof[name]["%.1f" % p][key] for p in powers])
            c2_, c1_, c0_ = np.polyfit(ps, v, 2)
            fit[name][key] = {"p_hat": float(-c1_ / (2 * c2_)), "sigma": float(1.0 / np.sqrt(c2_)) if c2_ > 0 else None}
        sg = lambda k: ("%.3f" % fit[name][k]["sigma"]) if fit[name][k]["sigma"] else "undefined (no minimum inside the scan)"
        print("  %-9s profiled power: Z only %.3f +- %s ; Z and J/psi %.3f +- %s" % (name, fit[name]["Z_only"]["p_hat"], sg("Z_only"), fit[name]["joint"]["p_hat"], sg("joint")))
    out = {"label": "probe, sandbox; closed world", "ell": ell, "truth_power": 1.0, "profile": prof, "fit": fit}
    first = os.path.join(HERE, "nj_powerka.json")
    if not SMOKE and os.path.exists(first):
        f1 = json.load(open(first, encoding="utf-8"))["fit"]
        summ = {}
        for key in ("Z_only", "joint"):
            v = np.array([f1[key]["p_hat"]] + [fit[n][key]["p_hat"] for n, s, _ in worlds if s is not None])
            summ[key] = {"replicas": v.tolist(), "mean": float(v.mean()), "sd": float(v.std(ddof=1)), "se": float(v.std(ddof=1) / np.sqrt(v.size)),
                         "no_noise": fit["no_noise"][key]["p_hat"]}
            print("  %s: five noisy replicas %s -> mean %.3f, scatter %.3f, standard error %.3f ; without noise %.3f"
                  % (key, " ".join("%.3f" % x for x in v), summ[key]["mean"], summ[key]["sd"], summ[key]["se"], summ[key]["no_noise"]))
        out["summary"] = summ
        out["tests"] = {"KP3": bool(all(abs(summ[k]["no_noise"] - 1.0) < 0.03 for k in summ)),
                        "KP4": bool(summ["joint"]["mean"] < 1.0 - 2.0 * summ["joint"]["se"])}
        print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "nj_powerka2%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def stage_window():
    """Control for the choice of the J/psi window, added after the data stage (2026-12-03).
    The adopted J/psi rows use the frozen window 2.95-3.25 and subtract no background; the window holds 9 to 26
    percent background per cell.  One free offset per (eta+, eta-, delta-phi) group removes whatever the background
    does to a group as a whole; what could leak into the fields is a dependence of the background share on phi.
    A narrower window (3.00-3.20, tau 2.5 MeV: two thirds of the width, so about a third less background under the
    peak and a shorter lever arm for it) would then give different fields.  Same Z rows, same strength, same code;
    only the J/psi rows change.  The two fits share most of their J/psi pairs, so agreement is necessary, not
    sufficient: a leak of size L in the adopted window shows here as a difference of roughly L / 2.
    Written before the run (probability):
      KW1 (0.7)  E's 96 bin averages from the two windows differ by less than one posterior error of the adopted fit, in rms.
      KW2 (0.6)  E on the fine grid correlates above 0.9 between the two windows (phi-mean of each eta row removed).
      KW3 (0.7)  O correlates above 0.999.
    """
    t0 = time.time()
    ell = 0.25 if not SMOKE else 0.176777
    ref = np.load(os.path.join(HERE, "nj_joint_data%s.npz" % TAG))
    BZ, BJ = Block("Z"), Block("Jc")
    (yz, wz), (yj, wj) = BZ.data(), BJ.data()
    zero = torch.zeros(2 * NG, dtype=F64, device=DEV)
    j_null = BJ.chi2(BJ.rows(zero), yj, wj)
    x, chis, pr, H, nit = solve([BZ, BJ], [yz, yj], [wz, wj], ell)
    E, O = fields(x)
    t, k = GN.tiers_of(H, prior(ell))
    cE, cO = GN.corr_centred(E, ref["E"]), GN.corr_centred(O, ref["O"])
    dE = (GN.centred(T.binned_of(E)) - GN.centred(T.binned_of(ref["E"]))) / ref["joint_sd_bin_E"]
    dO = (GN.centred(T.binned_of(O)) - GN.centred(T.binned_of(ref["O"]))) / ref["joint_sd_bin_O"]
    out = {"label": "probe, sandbox; real data, not a result", "ell": ell, "window": [RES["Jc"]["lo"], RES["Jc"]["hi"], RES["Jc"]["tau"]],
           "rows_J": BJ.nrow, "dof_J": BJ.dof(wj), "J_rows_chi2": {"no_fields": j_null, "joint_fields": chis[1]}, "Z_rows_chi2_joint": chis[0],
           "E_against_adopted": {"corr": cE[0], "rms_diff_over_rms": cE[1], "bins_diff_in_errors_rms": float(np.sqrt(np.mean(dE ** 2))), "bins_diff_in_errors_max": float(np.abs(dE).max())},
           "O_against_adopted": {"corr": cO[0], "rms_diff_over_rms": cO[1], "bins_diff_in_errors_rms": float(np.sqrt(np.mean(dO ** 2))), "bins_diff_in_errors_max": float(np.abs(dO).max())},
           "E_bins_in_errors": bin_sig(E, k["sd_bin_E"]), "E_bin_error_median": float(np.median(k["sd_bin_E"])), "iterations": nit}
    a = out["E_against_adopted"]
    out["tests"] = {"KW1": bool(a["bins_diff_in_errors_rms"] < 1.0), "KW2": bool(cE[0] > 0.9), "KW3": bool(cO[0] > 0.999)}
    print("narrow J/psi window %.2f-%.2f: %d rows (dof %d); chi2 of the J/psi rows %.1f with no fields, %.1f with the joint fields; Z rows %.1f"
          % (RES["Jc"]["lo"], RES["Jc"]["hi"], BJ.nrow, out["dof_J"], j_null, chis[1], chis[0]))
    print("  against the adopted window: E correlation %.3f (difference %.2f of the rms), bin averages differ by %.2f posterior errors in rms (largest %.1f)"
          % (cE[0], cE[1], a["bins_diff_in_errors_rms"], a["bins_diff_in_errors_max"]))
    print("  O correlation %.5f, bin averages differ by %.2f errors in rms ; E's bin averages in their own errors: rms %.2f, largest %.1f (bin error %.2e)"
          % (cO[0], out["O_against_adopted"]["bins_diff_in_errors_rms"], *out["E_bins_in_errors"], out["E_bin_error_median"]))
    print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "nj_window%s.json" % TAG), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    {"ka": stage_ka, "worldm": stage_worldm, "data": stage_data, "powerka": stage_powerka, "powerka2": stage_powerka2, "window": stage_window}[STAGE]()
