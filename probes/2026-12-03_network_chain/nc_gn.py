# -*- coding: utf-8 -*-
"""The two fields on the fine grid, solved by Gauss-Newton through the chain: the network's known answer, and the tiers.

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.

nc_run.py's network minimises   chi2(rows; fields) + prior on the bin averages + smoothness prior(ELL).
The same loss can be minimised with no network: put E and O on the fine grid (48 x 96 cells each; a muon reads the
cell it falls in, as the kernel reads its own map) and solve by Gauss-Newton.  The rows' Jacobian with respect to
every cell comes from the chain by automatic differentiation in ONE backward pass: a pair sits in exactly one row,
so the gradient of (the sum of all the row means) with respect to that pair's field value is its row's derivative;
adding these up over the pairs of a row whose muon falls in a cell fills J[row, cell].  (In the linear sandbox the
same solution was a single solve: nw_closed_form.py, where it reproduced the network's held-out chi2 to 1.4.)
Two uses:
  1. a known answer for the network ON THE CHAIN: same rows, same priors, same ELL -> the fields and the chi2 agree;
  2. the posterior covariance (J'WJ + P)^-1 at the solution: for every cell and for every 8 x 12 bin average, the
     error, its ratio to the prior's width, and the tier by the frozen lines 0.316 and 0.949.  This is the map the
     design draft's section 6 promises; a trained network alone does not give it.
What the grid does not have: structure below a cell (0.1 in eta, 3.75 degrees in phi), which the network could in
principle carry and the smoothness prior removes anyway.

Stages (NC_GN): worldm  the pseudo-rows of nc_run's world-M stage (copy A; scored on copy B), all four ELLs
                data    all the data at the ELL nc_run's data stage chose (and the 8:2 split along the ELLs)
Written before the run (2026-12-03; probability):
  GN1 (0.7)  world M: at ELL 0.25 and 0.125 the network's held-out chi2 is within 15 of Gauss-Newton's.
  GN2 (0.6)  world M, at the ELL the network's run chose: the network's O and Gauss-Newton's O correlate above 0.98
             on the fine grid (phi-mean of each eta row removed) and differ by less than 15 percent of the rms.
  GN3 (0.6)  world M: Gauss-Newton's held-out chi2 is smallest at the same ELL as the network's.
  GN4 (0.5)  data, all pairs, chosen ELL: the network's chi2 is within 10 of Gauss-Newton's and the two O
             correlate above 0.98.
  GN5 (0.5)  world M, chosen ELL: of the 96 bin averages of O (phi-mean of each eta bin removed) at least 60 are
             "fixed by the data" (ratio <= 0.316) and none is "back to the prior" (>= 0.949).
             [The denominator is the full prior (bin averages and smoothness), as written.  For half an hour on
             2026-12-03, before any run on the real pool, I changed the denominator of record to the bin scale;
             the smoke run undid that: on a pool that fixes nothing (posterior / full prior = 0.998) the ratio to
             the bin scale is 0.28 in all 96 bins, i.e. "fixed by the data" with no data, because the smoothness
             layer alone holds a bin average that tightly.  A tier must read "back to the prior" when the rows say
             nothing, so the full prior stays the denominator; the ratio to the bin scale is only reported.]
  GN6 (0.6)  world M, chosen ELL: truth minus estimate of the bin averages of O, in posterior errors, has a width
             between 0.8 and 1.5 (the linear sandbox: 1.24).
usage: NC_GN=worldm|data python -B nc_gn.py   (NC_SMOKE=1: the two-file pool, wiring only)
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("NC_STAGE", "ka")
import nc_run as R  # noqa: E402

C, T, DEV = R.C, R.T, R.DEV
sys.path.insert(0, os.path.join(R.PROBES, "2026-12-03_network_sandbox"))
import nw_closed_form as CF  # noqa: E402  (priors(ell) as matrices; the same numbers as Setup.penalties)

STAGE = os.environ.get("NC_GN", "worldm")
POOL = os.environ.get("NC_GN_POOL", "tenth")        # "tenth": the pairs nc_run's network uses; "full": every pair of the pool
CACHE_FULL = "D:/otus_program_data/probe_cache/phi_network_2026-12-03/z_chain_s1.npz"
FULL = POOL == "full"
TAG = ("_smoke" if R.SMOKE else "") + ("_full" if FULL else "")
CHUNK = 1_500_000
NEg, NPg, NG = 48, 96, 48 * 96
F64 = torch.float64


class Grid:
    def __init__(self, S):
        self.S, ch = S, S.ch
        cell = lambda e, p: (torch.clamp(((e.double() + 2.4) * (48 / 4.8)).to(torch.int64), 0, 47) * 96
                             + torch.clamp(((p.double() + np.pi) * (96 / (2.0 * np.pi))).to(torch.int64), 0, 95))
        self.cp, self.cn = cell(ch.eta_p, ch.phi_p), cell(ch.eta_n, ch.phi_n)
        lut = torch.full((C.NBIN,), -1, dtype=torch.int64, device=DEV)
        lut[S.tb] = torch.arange(S.nrow, device=DEV)
        self.rid = lut[ch.bin]
        self.P = {}

    def prior(self, ell):
        """The prior's matrix on the GPU; the copies that are kept stay on the CPU (680 MB each)."""
        if ell not in self.P:
            Pb, Ps = CF.priors(ell)
            self.P = {ell: Pb + Ps}                    # only the last one is kept
        return torch.as_tensor(self.P[ell], dtype=F64, device=DEV)

    def chunks(self):
        n = self.S.ch.n
        return [slice(a, min(a + CHUNK, n)) for a in range(0, n, CHUNK)]

    def row_sums(self, x):
        """sum ws and sum ws (m - M0) of every bin, pairs taken in chunks (no gradient)."""
        ch = self.S.ch
        E, O = x[:NG], x[NG:]
        s0 = torch.zeros(C.NBIN, dtype=F64, device=DEV)
        s1 = torch.zeros(C.NBIN, dtype=F64, device=DEV)
        with torch.no_grad():
            for sl in self.chunks():
                cp, cn = self.cp[sl], self.cn[sl]
                m = ch.mass(E[cp], O[cp], E[cn], O[cn], sl=sl)
                ws = ch.w[sl] * ch.soft(m)
                s0.index_add_(0, ch.bin[sl], ws)
                s1.index_add_(0, ch.bin[sl], ws * (m - C.M0))
        return s0, s1

    def rows(self, x):
        s0, s1 = self.row_sums(x)
        return (s1 / torch.clamp(s0, min=1e-30))[self.S.tb]

    def rows_and_jac(self, x):
        """Row means and their Jacobian with respect to every cell, in two passes over the pairs.
        Pass 1 gives every row's sum S0 and mean.  In pass 2, for the pairs of a chunk,
            d(mean_r) / d(field of pair i) = d/d(field_i) [ ws_i (x_i - mean_r) / S0_r ]   with mean_r, S0_r held fixed,
        which is exact for a ratio of sums; so memory does not grow with the pool."""
        ch, S = self.S.ch, self.S
        E, O = x[:NG], x[NG:]
        s0, s1 = self.row_sums(x)
        s0c = torch.clamp(s0, min=1e-30)
        mean_all = s1 / s0c
        J = torch.zeros((S.nrow, 2 * NG), dtype=F64, device=DEV)
        for sl in self.chunks():
            cp, cn, b = self.cp[sl], self.cn[sl], ch.bin[sl]
            leaves = [t.detach().clone().requires_grad_(True) for t in (E[cp], O[cp], E[cn], O[cn])]
            m = ch.mass(*leaves, sl=sl)
            scal = torch.sum(ch.w[sl] * ch.soft(m) * ((m - C.M0) - mean_all[b]) / s0c[b])
            g = torch.autograd.grad(scal, leaves)
            rid = self.rid[sl]
            ok = rid >= 0
            r = rid[ok]
            for gi, cell, off in ((g[0], cp, 0), (g[1], cp, NG), (g[2], cn, 0), (g[3], cn, NG)):
                J.index_put_((r, cell[ok] + off), gi[ok], accumulate=True)
        return mean_all[S.tb], J

    def white(self, V, w):
        """sqrt(w) x (V with the weighted mean of each offset group removed); V a vector or a matrix of columns."""
        S = self.S
        V2 = V if V.dim() == 2 else V[:, None]
        sw = torch.zeros(S.G, dtype=F64, device=DEV).index_add_(0, S.grp, w)
        m = torch.zeros((S.G, V2.shape[1]), dtype=F64, device=DEV).index_add_(0, S.grp, w[:, None] * V2) / torch.clamp(sw, min=1e-300)[:, None]
        out = (V2 - m[S.grp]) * torch.sqrt(w)[:, None]
        return out if V.dim() == 2 else out[:, 0]

    def solve(self, y, w, ell, iters=8, tol=1e-3, log=None, x0=None):
        """Gauss-Newton from zero fields.  -> x, chi2, prior term, H at the solution, number of iterations."""
        P = self.prior(ell)
        x = torch.zeros(2 * NG, dtype=F64, device=DEV) if x0 is None else x0.clone()      # x0: a warm start
        scale =torch.cat([torch.full((NG,), 2e-3, dtype=F64, device=DEV),
                           torch.as_tensor(np.repeat(np.where(np.abs(CF.ETA_C) < 1.2, 2e-3, 8e-3), NPg), dtype=F64, device=DEV)])
        H = None
        for it in range(iters):
            f, J = self.rows_and_jac(x)
            Jw, rw = self.white(J, w), self.white(y - f, w)
            H = Jw.T @ Jw + P
            dx = torch.linalg.solve(H, Jw.T @ rw - P @ x)
            x = x + dx
            step = float(torch.max(torch.abs(dx) / scale))
            if log:
                log(it, float(torch.sum(rw ** 2)), step)
            del J, Jw
            if step < tol:
                break
        with torch.no_grad():
            chi = float(torch.sum(self.white(y - self.rows(x), w) ** 2))
            pr = float(x @ (P @ x))
        Hc = H.cpu()                                   # H of the last iteration, kept on the CPU
        del H, P
        torch.cuda.empty_cache()
        return x, chi, pr, Hc, it + 1


def centred(a):
    return a - a.mean(axis=1, keepdims=True)


def corr_centred(a, b):
    a, b = centred(a), centred(b)
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b))), float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b * b)))


def tiers_of(H, P):
    """Posterior against prior, per cell and per 8 x 12 bin average, phi-mean of each eta row / bin removed."""
    post = torch.linalg.inv(H.to(DEV)).cpu().numpy()
    torch.cuda.empty_cache()
    prior = torch.linalg.inv(P.to(DEV)).cpu().numpy()
    del P
    torch.cuda.empty_cache()
    Tb = np.eye(NPg) - 1.0 / NPg

    def cell_sd(Cm, off):
        o = np.empty(NG)
        for r in range(NEg):
            sl = slice(off + r * NPg, off + (r + 1) * NPg)
            o[r * NPg:(r + 1) * NPg] = np.diag(Tb @ Cm[sl, sl] @ Tb)
        return np.sqrt(np.clip(o, 0, None))
    B = np.zeros((96, NG))
    idx = np.arange(NG).reshape(NEg, NPg)
    for be in range(8):
        for bp in range(12):
            B[be * 12 + bp, idx[be * 6:(be + 1) * 6, bp * 8:(bp + 1) * 8].reshape(-1)] = 1.0 / 48.0
    Tbin = np.kron(np.eye(8), np.eye(12) - 1.0 / 12.0)
    bin_sd = lambda Cm, off: np.sqrt(np.clip(np.diag(Tbin @ (B @ Cm[off:off + NG, off:off + NG] @ B.T) @ Tbin), 0, None))
    count = lambda r: {"data": int((r <= 0.316).sum()), "partial": int(((r > 0.316) & (r < 0.949)).sum()), "prior": int((r >= 0.949).sum())}
    # The tier of a quantity is  posterior error / error under the FULL prior (bin averages and smoothness): what the
    # rows add to everything that is not the rows.  It reads 1 when the rows say nothing.
    # Reported next to it, not used for tiers: the posterior error over the BIN SCALE (2e-3; 8e-3 for O beyond
    # |eta| 1.2; times sqrt(1 - 1/12) for the removed phi-mean), the scale with a stated origin (the family's prior
    # widths of c and s).  It cannot serve as the denominator: the smoothness layer alone holds a bin average to
    # about 0.28 of it at ELL = 0.25, so it reads "fixed by the data" with no data at all (the smoke run).
    # A caveat that goes with the tiers: the smoothness layer is a regulariser chosen on held-out rows, not a belief;
    # in world M the truth's bin averages are 3.3 times the width the full prior gives them (nw_closed_form.py).
    s_bin = {"E": np.full(96, 2e-3), "O": np.repeat(np.where(np.isin(np.arange(8), (2, 3, 4, 5)), 2e-3, 8e-3), 12)}
    out, keep = {}, {}
    for name, off in (("E", 0), ("O", NG)):
        sc, pc = cell_sd(post, off), cell_sd(prior, off)
        sb, pb = bin_sd(post, off), bin_sd(prior, off)
        rs = sb / (s_bin[name] * np.sqrt(1.0 - 1.0 / 12.0))
        inner = np.repeat(np.abs(CF.ETA_C) < 1.2, NPg)
        out[name] = {"cells": count(sc / pc), "bins": count(sb / pb), "median_ratio_cells": float(np.median(sc / pc)), "median_ratio_bins": float(np.median(sb / pb)),
                     "bins_against_bin_scale": count(rs), "median_ratio_bins_against_bin_scale": float(np.median(rs)), "largest_ratio_bins_against_bin_scale": float(rs.max()),
                     "median_error_cell_inner": float(np.median(sc[inner])), "median_error_cell_outer": float(np.median(sc[~inner])),
                     "median_error_bin_inner": float(np.median(sb.reshape(8, 12)[2:6])), "median_error_bin_outer": float(np.median(sb.reshape(8, 12)[[0, 1, 6, 7]])),
                     "median_prior_bin_inner": float(np.median(pb.reshape(8, 12)[2:6])), "median_prior_bin_outer": float(np.median(pb.reshape(8, 12)[[0, 1, 6, 7]]))}
        keep.update({"sd_cell_" + name: sc.reshape(NEg, NPg), "rho_cell_" + name: (sc / pc).reshape(NEg, NPg),
                     "sd_bin_" + name: sb.reshape(8, 12), "rho_bin_" + name: (sb / pb).reshape(8, 12)})
    return out, keep


def print_tiers(tag, t):
    for name in ("O", "E"):
        r = t[name]
        print("  %s  %s: 96 bin averages against the bin scale %s (median ratio %.3f, largest %.3f) ; against the full prior %s (median %.3f) ; error %.2e inside |eta| 1.2, %.2e beyond (full prior alone %.2e, %.2e) ; 4,608 cells against the full prior %s (median %.3f; error %.2e, %.2e)"
              % (tag, name, r["bins_against_bin_scale"], r["median_ratio_bins_against_bin_scale"], r["largest_ratio_bins_against_bin_scale"], r["bins"], r["median_ratio_bins"],
                 r["median_error_bin_inner"], r["median_error_bin_outer"], r["median_prior_bin_inner"], r["median_prior_bin_outer"],
                 r["cells"], r["median_ratio_cells"], r["median_error_cell_inner"], r["median_error_cell_outer"]), flush=True)


def stage_worldm(S, G):
    t0 = time.time()
    ch = S.ch
    cmap = ch.cmap.cpu().numpy()
    w = S.weights(S.var_d)
    sig = np.sqrt(S.var_d + S.var_m)
    with torch.no_grad():
        y_true = ch.sums(ch.mass_truth())[1][S.tb]
    yA = y_true + torch.as_tensor(np.random.default_rng(20261250).standard_normal(S.nrow) * sig, device=DEV)
    yB = y_true + torch.as_tensor(np.random.default_rng(20261251).standard_normal(S.nrow) * sig, device=DEV)
    with torch.no_grad():
        val_true = float(torch.sum(G.white(yB - y_true, w) ** 2))
        val_null = float(torch.sum(G.white(yB - G.rows(torch.zeros(2 * NG, dtype=F64, device=DEV)), w) ** 2))
    compare = not R.SMOKE and not FULL
    net = json.load(open(os.path.join(HERE, "nc_worldm.json"), encoding="utf-8")) if compare else None
    nf = np.load(os.path.join(HERE, "nc_worldm_fields.npz")) if compare else None
    out = {"label": "probe, sandbox; closed world", "pool": POOL, "n_pairs": ch.n, "n_rows": S.nrow, "n_groups": S.G, "val_true_fields": val_true, "val_null": val_null, "ells": {}}
    print("pairs %d, rows %d in %d groups (n - G = %d); held-out chi2 with no fields %.1f, with the true fields %.1f" % (ch.n, S.nrow, S.G, S.nrow - S.G, val_null, val_true), flush=True)
    keepH = {}
    for ell in (R.ELLS if not R.SMOKE else (0.25,)):
        x, chi, pr, H, nit = G.solve(yA, w, ell, log=lambda it, c, s: print("     ELL %g iteration %d: chi2 before the step %.1f, largest step %.1e of the prior scale" % (ell, it, c, s), flush=True))
        with torch.no_grad():
            val = float(torch.sum(G.white(yB - G.rows(x), w) ** 2))
        E, O = x[:NG].reshape(NEg, NPg).cpu().numpy(), x[NG:].reshape(NEg, NPg).cpu().numpy()
        c_f, d_f = T.corr(O, cmap)
        rec = {"chi2_train": chi, "chi2_val": val, "prior_term": pr, "iterations": nit, "corr_fine": c_f, "rms_diff_over_truth": d_f,
               "corr_binned": T.corr(T.binned_of(O), T.binned_of(cmap))[0], "E_over_O": R.e_over_o(E, O)}
        if net is not None:
            ns = [net["seeds"][s][str(ell)] for s in ("11", "12")]
            rec["network_val"] = [r["val"] for r in ns]
            rec["network_train"] = [r["chi2"] for r in ns]
            rec["network_corr_fine"] = [r["corr_fine"] for r in ns]
            cc = [corr_centred(nf["s%d_ell%g_O" % (s, ell)], O) for s in (11, 12)]
            rec["network_O_against_gn"] = {"corr": [c[0] for c in cc], "rms_diff_over_rms": [c[1] for c in cc]}
        out["ells"][str(ell)] = rec
        keepH[ell] = (x, H)
        print("  ELL %-7g Gauss-Newton (%d iterations): train %.1f  held-out %.1f | O against the truth: fine %.3f, 8 x 12 %.4f | rms(E)/rms(O) %.3f%s   (%.0f s)"
              % (ell, nit, chi, val, c_f, rec["corr_binned"], rec["E_over_O"],
                 "" if net is None else "  || network: train %s held-out %s ; its O against Gauss-Newton's: correlation %s, difference %s of the rms"
                 % (" ".join("%.1f" % v for v in rec["network_train"]), " ".join("%.1f" % v for v in rec["network_val"]),
                    " ".join("%.4f" % v for v in rec["network_O_against_gn"]["corr"]), " ".join("%.3f" % v for v in rec["network_O_against_gn"]["rms_diff_over_rms"])),
                 time.time() - t0), flush=True)
    best_gn = float(min(out["ells"], key=lambda e: out["ells"][e]["chi2_val"]))
    out["best_ell_gn"] = best_gn
    ell_t = float(net["best_ell"]) if net is not None else best_gn
    x, H = keepH[ell_t]
    tiers, keep = tiers_of(H, G.prior(ell_t))
    out["tiers_at_ell"] = ell_t
    out["tiers"] = tiers
    print_tiers("world M, ELL %g" % ell_t, tiers)
    # is the posterior honest?  truth minus estimate, in posterior errors (phi-mean of each eta row / bin removed)
    Efin, Ofin = x[:NG].reshape(NEg, NPg).cpu().numpy(), x[NG:].reshape(NEg, NPg).cpu().numpy()
    pull = (centred(T.binned_of(Ofin)) - centred(T.binned_of(cmap))) / keep["sd_bin_O"]
    pc = (centred(Ofin) - centred(cmap)) / keep["sd_cell_O"]
    pe = centred(T.binned_of(Efin)) / keep["sd_bin_E"]
    out["pull_bins_O"] = {"mean": float(pull.mean()), "width": float(pull.std()), "largest": float(np.abs(pull).max())}
    out["pull_cells_O"] = {"width": float(pc.std()), "largest": float(np.abs(pc).max())}
    out["pull_bins_E"] = {"width": float(pe.std()), "largest": float(np.abs(pe).max())}
    print("  truth minus estimate in posterior errors: bin averages of O mean %+.2f, width %.2f, largest %.2f ; cells of O width %.2f ; bin averages of E (truth 0) width %.2f"
          % (pull.mean(), pull.std(), np.abs(pull).max(), pc.std(), pe.std()))
    print("Gauss-Newton's held-out chi2 is smallest at ELL %g%s" % (best_gn, "" if net is None else " (the network's run chose %g)" % net["best_ell"]))
    if net is not None:
        r25, r125, rb = out["ells"]["0.25"], out["ells"]["0.125"], out["ells"][str(ell_t)]
        out["tests"] = {"GN1": bool(all(abs(v - r["chi2_val"]) < 15 for r in (r25, r125) for v in r["network_val"])),
                        "GN2": bool(min(rb["network_O_against_gn"]["corr"]) > 0.98 and max(rb["network_O_against_gn"]["rms_diff_over_rms"]) < 0.15),
                        "GN3": bool(best_gn == float(net["best_ell"])),
                        "GN5": bool(tiers["O"]["bins"]["data"] >= 60 and tiers["O"]["bins"]["prior"] == 0),
                        "GN5_against_bin_scale": bool(tiers["O"]["bins_against_bin_scale"]["data"] >= 60 and tiers["O"]["bins_against_bin_scale"]["prior"] == 0),
                        "GN6": bool(0.8 < out["pull_bins_O"]["width"] < 1.5)}
        print(out["tests"], " %.0f s" % (time.time() - t0))
    np.savez(os.path.join(HERE, "nc_gn_worldm%s.npz" % TAG), E=Efin, O=Ofin, cmap=cmap, **keep)
    json.dump(out, open(os.path.join(HERE, "nc_gn_worldm%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def stage_data(S, G):
    t0 = time.time()
    d = S.dfold
    s0f, mean_f, var_f = C.data_rows(d.sum(axis=0)[S.bins])
    compare = not FULL
    net = json.load(open(os.path.join(HERE, "nc_data_run.json"), encoding="utf-8")) if compare else None
    nf = np.load(os.path.join(HERE, "nc_data_fields.npz")) if compare else None
    out = {"label": "probe, sandbox; real data, not a result", "pool": POOL, "n_pairs": S.ch.n, "n_rows": S.nrow, "n_groups": S.G, "split": {}}
    print("pairs %d, rows %d in %d groups ; share of the data's pairs in these rows %.3f ; var_m / var_d median %.2f"
          % (S.ch.n, S.nrow, S.G, float(S.s0d.sum() / d.sum(axis=0)[:, 0].sum()), float(np.median(S.var_m / S.var_d))), flush=True)
    out["share_of_data_pairs"] = float(S.s0d.sum() / d.sum(axis=0)[:, 0].sum())
    out["var_m_over_var_d_median"] = float(np.median(S.var_m / S.var_d))

    # the 8:2 split along the ELLs (as nc_run.stage_data)
    def part(folds):
        s0, mean, _ = C.data_rows(d[list(folds)].sum(axis=0)[S.bins])
        with np.errstate(divide="ignore", invalid="ignore"):
            var = var_f * s0f / s0
        ok = (s0 >= 10) & np.isfinite(mean)
        return torch.as_tensor(np.where(ok, mean, 0.0), device=DEV), S.weights(np.where(ok, var, np.inf)), int(ok.sum())
    # 8:2.  With the whole pool the held-out fifth is rotated and the five held-out chi2 are summed
    # (nw_split_closed_form.py: of the schemes tried the rotation chooses most steadily), on a grid of factors of
    # sqrt(2).  With the tenth of the pool only the rotation that holds out folds 8 and 9 is run, on the
    # network's four ELLs: that is nc_run's split, like for like.
    # (2026-12-03, before this stage ran on the whole pool: one rotation here too.  The rotated choice moved to
    #  nc_gn_honest.py, which scores the held-out rows against model pairs the training did not use; this stage
    #  keeps nc_run's split -- held-out data against the SAME model pairs -- for comparison.)
    rotations = [(8, 9)]
    # (the grid was extended from 7 to 11 values, down to 0.0156, after nc_run's data stage showed the held-out chi2
    #  still falling at 0.0625, the smallest ELL of its scan; written before any Gauss-Newton run on the data)
    ells = tuple(0.5 / np.sqrt(2.0) ** k for k in range(11)) if FULL else R.ELLS
    prev = {}
    if R.SMOKE:
        rotations, ells = rotations[:2], tuple(ells[2:4])
    parts = [(part([f for f in range(10) if f not in ho]), part(ho)) for ho in rotations]
    with torch.no_grad():
        null_rows = G.rows(torch.zeros(2 * NG, dtype=F64, device=DEV))
        val_null = [float(torch.sum(G.white(yB - null_rows, wB) ** 2)) for (_, (yB, wB, _)) in parts]
    out["rotations"], out["heldout_rows"], out["val_null"] = [list(r) for r in rotations], [p[1][2] for p in parts], val_null
    for e in ells:
        vals, trains, its = [], [], []
        for k, ((yA, wA, _), (yB, wB, _)) in enumerate(parts):
            x, chi, pr, H, nit = G.solve(yA, wA, e, x0=prev.get(k))      # warm start from the previous ELL of this rotation
            prev[k] = x
            with torch.no_grad():
                vals.append(float(torch.sum(G.white(yB - G.rows(x), wB) ** 2)))
            trains.append(chi)
            its.append(nit)
            del H
        rec = {"chi2_train": trains, "chi2_val": vals, "chi2_val_sum": float(np.sum(vals)), "iterations": its}
        if net is not None:
            rec.update({"network_train": net["path"][str(e)]["chi2"], "network_val": net["path"][str(e)]["val"]})
        out["split"]["%.6g" % e] = rec
        print("  8:2, ELL %-8.4g Gauss-Newton: held-out chi2 %s (sum %.1f; no fields %.1f; held-out rows %d) ; train %s%s   (%.0f s)"
              % (e, " ".join("%.1f" % v for v in vals), rec["chi2_val_sum"], float(np.sum(val_null)), int(np.sum(out["heldout_rows"])), " ".join("%.1f" % v for v in trains),
                 "" if net is None else "  || network: train %.1f held-out %.1f" % (rec["network_train"], rec["network_val"]), time.time() - t0), flush=True)
    best_gn = float(min(out["split"], key=lambda e: out["split"][e]["chi2_val_sum"]))
    out["best_ell_gn"] = best_gn
    ell = float(net["best_ell"]) if net is not None else best_gn
    out["ell"] = ell
    # all the data at that ELL
    y, w = torch.as_tensor(mean_f, device=DEV), S.weights(var_f)
    with torch.no_grad():
        chi_null = float(torch.sum(G.white(y - G.rows(torch.zeros(2 * NG, dtype=F64, device=DEV)), w) ** 2))
    x, chi, pr, H, nit = G.solve(y, w, ell)
    E, O = x[:NG].reshape(NEg, NPg).cpu().numpy(), x[NG:].reshape(NEg, NPg).cpu().numpy()
    out["all_data"] = {"chi2": chi, "prior_term": pr, "iterations": nit, "chi2_no_fields": chi_null, "E_over_O": R.e_over_o(E, O),
                       "rms_O": float(np.sqrt(np.mean(centred(O) ** 2))), "rms_E": float(np.sqrt(np.mean(centred(E) ** 2)))}
    a = out["all_data"]
    print("  all data, ELL %g, Gauss-Newton (%d iterations): chi2 %.1f (no fields %.1f; rows %d, groups %d, n - G = %d) ; rms(E)/rms(O) %.3f"
          % (ell, nit, chi, chi_null, S.nrow, S.G, S.nrow - S.G, a["E_over_O"]), flush=True)
    if net is not None:
        cc = [corr_centred(nf["s%d_O" % s], O) for s in (11, 12)]
        ce = [corr_centred(nf["s%d_E" % s], E) for s in (11, 12)]
        a.update({"network_chi2": [net["chi2_all_data"][s] for s in ("11", "12")],
                  "network_O_against_gn": {"corr": [c[0] for c in cc], "rms_diff_over_rms": [c[1] for c in cc]},
                  "network_E_against_gn": {"corr": [c[0] for c in ce], "rms_diff_over_rms": [c[1] for c in ce]}})
        print("     network: chi2 %s ; its O against Gauss-Newton's: correlation %s, difference %s of the rms ; its E: correlation %s"
              % (" ".join("%.1f" % v for v in a["network_chi2"]), " ".join("%.4f" % v for v in a["network_O_against_gn"]["corr"]),
                 " ".join("%.3f" % v for v in a["network_O_against_gn"]["rms_diff_over_rms"]), " ".join("%.3f" % v for v in a["network_E_against_gn"]["corr"])), flush=True)
    tiers, keep = tiers_of(H, G.prior(ell))
    out["tiers"] = tiers
    print_tiers("data, ELL %g" % ell, tiers)
    # the first harmonic of O per eta bin, next to the binned map of the phi_map probe (another selection, a hard window)
    ma = json.load(open(os.path.join(R.PROBES, "2026-12-03_phi_map", "map_analysis.json"), encoding="utf-8"))
    ref = ma["against_model_without_map"]["odd_harmonics"]
    c_ref, s_ref = np.array([r["cos1"] for r in ref]), np.array([r["sin1"] for r in ref])
    c_gn, s_gn = R.harmonic1(centred(T.binned_of(O)))
    a.update({"cos1": c_gn.tolist(), "sin1": s_gn.tolist(), "cos1_binned_map": c_ref.tolist(), "sin1_binned_map": s_ref.tolist()})
    print("  cos amplitude of O per eta bin (x1e3): Gauss-Newton %s" % " ".join("%+.2f" % (1e3 * v) for v in c_gn))
    print("                                         binned map %s" % " ".join("%+.2f" % (1e3 * v) for v in c_ref))
    print("  sin amplitude of O per eta bin (x1e3): Gauss-Newton %s" % " ".join("%+.2f" % (1e3 * v) for v in s_gn))
    print("                                         binned map %s" % " ".join("%+.2f" % (1e3 * v) for v in s_ref))
    if FULL and os.path.exists(os.path.join(HERE, "nc_gn_data.npz")):
        t10 = np.load(os.path.join(HERE, "nc_gn_data.npz"))
        a["O_against_tenth_pool"] = corr_centred(t10["O"], O)
        print("  O of the tenth-of-the-pool solution against this one: correlation %.4f, difference %.3f of the rms" % a["O_against_tenth_pool"])
    print("Gauss-Newton's held-out chi2 is smallest at ELL %g%s" % (best_gn, "" if net is None else " (the network's run chose %g)" % net["best_ell"]))
    if net is not None:
        out["tests"] = {"GN4": bool(all(abs(v - chi) < 10 for v in a["network_chi2"]) and min(a["network_O_against_gn"]["corr"]) > 0.98)}
        print(out["tests"], " %.0f s" % (time.time() - t0))
    np.savez(os.path.join(HERE, "nc_gn_data%s.npz" % TAG), E=E, O=O, **keep)
    json.dump(out, open(os.path.join(HERE, "nc_gn_data%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def main():
    S = R.Setup(R.CACHE if R.SMOKE else CACHE_FULL, 1) if FULL else R.Setup()
    G = Grid(S)
    {"worldm": stage_worldm, "data": stage_data}[STAGE](S, G)


if __name__ == "__main__":
    main()
