# -*- coding: utf-8 -*-
"""The network route on the differentiable chain: known answers, world M, and a first pass on the data's rows.

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.  Decisions of 2026-12-03 (Ziqing) built in:
fields with the structure in the formula (E and q pT/45 O), base kernel WITHOUT the simulated map, loss on row
statistics, the route's own statistic (nc_data.py's docstring), world M as the first gate, the resolution field left
for the second step, the smoothness strength chosen on held-out rows.

Stages (NC_STAGE):
  ka       KC1a  no fields: the chain's mass equals the engine's (map off), largest difference below 1e-9 GeV
           KC1b  O = the simulated map looked up as the kernel does: the chain's mass equals the engine's with the map
                 switched on, largest difference below 1e-6 GeV
           KC2   the gradient of the rows' chi2 along a fixed field direction, autograd against a central difference:
                 relative difference below 1e-4
           KC3   the rows of this chain at no fields, summed inside the six Z cells with a hard window, give the same
                 weight as the engine's rows (a wiring check of the bins): relative difference below 1e-9
           After the smoke run on the two-file pool (KC1a 1.6e-13, KC1b 1.05e-5 GeV, KC2 1.2e-6, KC3 2.4e-3), before
           the real run, two of these lines were found to be wrongly set (my mistakes; the lines above are kept and
           judged as written):
             KC1b: the kernel returns the reconstructed pT in float32, so the engine's residual carries a relative
                   rounding of about 1e-7 that differs between its map-on and map-off passes: about 1e-5 GeV on a
                   91 GeV mass.  Added KC1c: the rms of the difference is below 5e-6 GeV and no pair is above
                   1e-4 GeV (a wrong lookup or factor would give 0.3 GeV, the rms effect of the map).
             KC3:  the chain keeps one pair in ten, the engine's rows all of them, so the two weights agree only to
                   the sampling error.  Corrected line KC3': within 0.5 percent on the real pool.
  worldm   pseudo-rows from the chain with the simulated map as the field, plus noise of the data's size; the network
           is trained along ELL = 0.5, 0.25, 0.125, 0.0625 on one copy and scored on an independent copy.
  data     the data's rows; folds 0-7 train, 8-9 held out (8:2); ELL chosen on the held-out rows; then all the data
           at that ELL, two seeds.

Written before the stages were run (2026-12-03; probability):
  C1 (0.7)  world M: the held-out chi2 is smallest at ELL 0.25 or 0.125 (the linear sandbox: 0.25).
  C2 (0.6)  world M: at that ELL the network's O correlates with the truth at 0.90 or more on the fine grid, and
            rms(E) / rms(O) is below 0.1.
  C3 (0.6)  world M: its held-out chi2 exceeds the held-out chi2 of the TRUE fields by less than 250.
  D1 (0.6)  data: the held-out chi2 is smallest at ELL 0.25 or 0.125.
  D2 (0.6)  data: the cos amplitude of the bin-averaged O in each eta bin has the binned map's sign in all eight bins
            and is within 1e-3 of it in the six bins with |eta| < 1.8  (map_analysis.json, against the model without
            the map; another selection and a hard window there).
  D3 (0.7)  data: two seeds' bin-averaged O differ by less than 0.3 of the binned map's bin error (median).
  D4 (0.5)  data: chi2 of the held-out rows divided by their number, at the chosen ELL, between 0.95 and 1.25.
usage: NC_STAGE=ka|worldm|data python -B nc_run.py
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
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_network_sandbox"))
import nc_chain as C  # noqa: E402
import nw_train as T  # noqa: E402  (Net, feats, corr, binned_of)

STAGE = os.environ.get("NC_STAGE", "ka")
SMOKE = os.environ.get("NC_SMOKE") == "1"          # the two-file pool: a wiring check only
CACHE = "D:/otus_program_data/probe_cache/phi_network_2026-12-03/z_chain%s.npz" % ("_smoke" if SMOKE else "")
DEV = torch.device("cuda")
NE, NP, NBIN = C.NE, C.NP, C.NBIN
ELLS = (0.5, 0.25, 0.125, 0.0625)
STEPS, LB_FIRST, LB_NEXT = 600, 400, 300
ETA_C = -2.4 + (np.arange(48) + 0.5) * 0.1
PHI_C = -np.pi + (np.arange(96) + 0.5) * (2 * np.pi / 96)


class Setup:
    """The chain, the valid rows, their weights and offset groups, the fine grid for the priors."""

    def __init__(self, cache=None, pair_stride=2, pair_offset=0):
        self.ch = C.Chain(cache or CACHE, pair_stride=pair_stride, pair_offset=pair_offset)
        d = np.load(os.path.join(HERE, "nc_data_Z.npz"))["sums"]
        self.dfold = d
        s0d, mean_d, var_d = C.data_rows(d.sum(axis=0))
        with torch.no_grad():
            m0 = self.ch.mass()
            s0m, mean_m, var_m, w2 = self.ch.sums(m0)
        neff = (s0m ** 2 / torch.clamp(w2, min=1e-300)).cpu().numpy()
        ok = (s0d >= 100) & (neff >= 100) & np.isfinite(var_d) & (var_d > 0)
        self.bins = np.flatnonzero(ok)
        self.nrow = int(self.bins.size)
        self.tb = torch.as_tensor(self.bins, device=DEV)
        g, self.G = C.groups_of(self.bins)
        self.grp = torch.as_tensor(g, device=DEV)
        self.var_d, self.var_m = var_d[ok], var_m.cpu().numpy()[ok]
        self.mean_d, self.s0d = mean_d[ok], s0d[ok]
        self.base = mean_m.cpu().numpy()[ok]
        ee, pp = np.meshgrid(ETA_C, PHI_C, indexing="ij")
        self.g_eta = torch.as_tensor(ee.reshape(-1), device=DEV, dtype=torch.float32)
        self.g_phi = torch.as_tensor(pp.reshape(-1), device=DEV, dtype=torch.float32)
        inner = np.isin(np.arange(NE), (2, 3, 4, 5))
        self.scale_E = torch.full((NE, NP), 2e-3, dtype=torch.float64, device=DEV)
        self.scale_O = torch.as_tensor(np.repeat(np.where(inner, 2e-3, 8e-3)[:, None], NP, axis=1), device=DEV, dtype=torch.float64)
        self.sO = torch.as_tensor(np.where(np.abs(ETA_C) < 1.2, 2e-3, 8e-3), device=DEV, dtype=torch.float64)[:, None]
        self.sE = torch.full_like(self.sO, 2e-3)

    def weights(self, var_d):
        return torch.as_tensor(1.0 / (var_d + self.var_m), device=DEV, dtype=torch.float64)

    def demean(self, v, w):
        sw = torch.zeros(self.G, dtype=torch.float64, device=DEV).index_add_(0, self.grp, w)
        m = torch.zeros(self.G, dtype=torch.float64, device=DEV).index_add_(0, self.grp, w * v) / torch.clamp(sw, min=1e-300)
        return v - m[self.grp]

    def rows(self, fields=None):
        ch = self.ch
        if fields is None:
            m = ch.mass()
        else:
            Ep, Op = fields(ch.eta_p, ch.phi_p)
            En, On = fields(ch.eta_n, ch.phi_n)
            m = ch.mass(Ep.double(), Op.double(), En.double(), On.double())
        return ch.sums(m)[1][self.tb]

    def grid(self, net):
        E, O = net(self.g_eta, self.g_phi)
        return E.double().reshape(48, 96), O.double().reshape(48, 96)

    def penalties(self, net, ell):
        E, O = self.grid(net)
        Eb, Ob = E.reshape(NE, 6, NP, 8).mean(dim=(1, 3)), O.reshape(NE, 6, NP, 8).mean(dim=(1, 3))
        prior = torch.sum((Eb / self.scale_E) ** 2) + torch.sum((Ob / self.scale_O) ** 2)
        le, lp, de, dp = 0.6 * ell, (np.pi / 6.0) * ell, 0.1, 2.0 * np.pi / 96.0
        sm = 0.0
        for F, s in ((E, self.sE), (O, self.sO)):
            s_mid = 0.5 * (s[1:] + s[:-1])
            sm = sm + torch.sum(((F[1:] - F[:-1]) / (s_mid * de / le)) ** 2) + torch.sum(((F - torch.roll(F, 1, dims=1)) / (s * dp / lp)) ** 2)
        return prior, sm

    def chi2(self, pred, y, w):
        return torch.sum(w * self.demean(y - pred, w) ** 2)


def train_path(S, y, w, seed, ells=ELLS, log=None):
    """One network along the ELLs (strongest prior first, warm start).  -> {ell: dict}."""
    torch.manual_seed(int(seed))
    net = T.Net(seed).to(DEV)
    yt = torch.as_tensor(y, device=DEV, dtype=torch.float64)
    out = {}
    for i, ell in enumerate(ells):
        def total():
            chi = S.chi2(S.rows(net), yt, w)
            pr, sm = S.penalties(net, ell)
            return chi, pr, sm
        if i == 0:
            opt = torch.optim.Adam(net.parameters(), lr=3e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=1e-4)
            for _ in range(STEPS):
                opt.zero_grad(set_to_none=True)
                c_, p_, s_ = total()
                (c_ + p_ + s_).backward()
                opt.step()
                sched.step()
        lb = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=(LB_FIRST if i == 0 else LB_NEXT), history_size=50,
                               tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe")

        def closure():
            lb.zero_grad(set_to_none=True)
            c_, p_, s_ = total()
            (c_ + p_ + s_).backward()
            return c_ + p_ + s_
        lb.step(closure)
        with torch.no_grad():
            c_, p_, s_ = total()
            E, O = S.grid(net)
            out[ell] = {"chi2": float(c_), "prior": float(p_), "smooth": float(s_), "pred": S.rows(net).clone(),
                        "E": E.cpu().numpy(), "O": O.cpu().numpy()}
        if log:
            log(ell, out[ell])
    return out


def centred(a):
    return a - a.mean(axis=1, keepdims=True)


def e_over_o(E, O):
    return float(np.sqrt(np.mean(centred(E) ** 2)) / np.sqrt(np.mean(centred(O) ** 2)))


def harmonic1(Ob):
    """cos and sin amplitude per eta bin of an (8, 12) map."""
    ph = -np.pi + (np.arange(NP) + 0.5) * np.pi / 6.0
    return (2.0 / NP) * (Ob * np.cos(ph)[None, :]).sum(axis=1), (2.0 / NP) * (Ob * np.sin(ph)[None, :]).sum(axis=1)


def stage_ka(S):
    ch = S.ch
    with torch.no_grad():
        m0 = ch.mass()
        k1a = float(torch.max(torch.abs(m0 - ch.m_off)))
        mt = ch.mass_truth()
        k1b = float(torch.max(torch.abs(mt - ch.m_on)))
        k1c = float(torch.sqrt(torch.mean((mt - ch.m_on) ** 2)))
        map_rms = float(torch.sqrt(torch.mean((ch.m_on - ch.m_off) ** 2)))
        # KC3: hard window, six Z cells -> the engine's rows (map_model_Z.npz, id B0), same pool share
        ref = np.load(os.path.join(PROBES, "2026-12-03_phi_map", "map_model_Z%s.npz" % ("_smoke" if SMOKE else "")))
        refB0 = ref["sums"][[str(t) for t in ref["ids"]].index("B0")].reshape(-1, ref["sums"].shape[-1])[:, 0]
        hard = (ch.zcell & (ch.m_off >= C.LO) & (ch.m_off < C.HI)).to(torch.float64) * ch.w
        mine = torch.zeros(NBIN, dtype=torch.float64, device=DEV).index_add_(0, ch.bin, hard).cpu().numpy()
        k3 = float(abs(mine.sum() * ch.pool_stride / refB0.sum() - 1.0))
    # KC2: gradient along a fixed smooth field direction
    w = S.weights(S.var_d)
    with torch.no_grad():
        y = S.rows(lambda e, p: (torch.zeros_like(e), 3e-3 * torch.cos(p) * torch.tanh(e)))      # some pseudo-data
    direction = lambda e, p, a: (a * 1e-3 * torch.sin(2 * p) * (e / 2.4), a * 2e-3 * torch.cos(p + 0.3) * (1 + 0.3 * e))
    a = torch.zeros((), dtype=torch.float32, device=DEV, requires_grad=True)
    chi = S.chi2(S.rows(lambda e, p: direction(e, p, a)), y, w)
    (ga,) = torch.autograd.grad(chi, a)
    h = 1e-2
    with torch.no_grad():
        cp = S.chi2(S.rows(lambda e, p: direction(e, p, torch.tensor(h, device=DEV))), y, w)
        cm = S.chi2(S.rows(lambda e, p: direction(e, p, torch.tensor(-h, device=DEV))), y, w)
    fd = float((cp - cm) / (2 * h))
    k2 = abs(float(ga) / fd - 1.0)
    out = {"KC1a_max_abs_GeV": k1a, "KC1b_max_abs_GeV": k1b, "KC1c_rms_GeV": k1c, "map_effect_rms_GeV": map_rms, "KC2_rel": k2, "KC2_autograd": float(ga), "KC2_central_difference": fd,
           "KC3_rel": k3, "n_pairs": ch.n, "pool_stride": ch.pool_stride, "n_rows": S.nrow, "n_groups": S.G,
           "tests": {"KC1a": bool(k1a < 1e-9), "KC1b": bool(k1b < 1e-6), "KC1c": bool(k1c < 5e-6 and k1b < 1e-4), "KC2": bool(k2 < 1e-4),
                     "KC3": bool(k3 < 1e-9), "KC3'": bool(k3 < 5e-3)}}
    print("pairs %d (one in %d of the pool), rows %d in %d offset groups" % (ch.n, ch.pool_stride, S.nrow, S.G))
    print("KC1a %.2e GeV   KC1b max %.2e GeV, rms %.2e GeV (the map moves masses by %.3f GeV rms)   KC2 autograd %.6e against %.6e (relative %.1e)   KC3 %.1e"
          % (k1a, k1b, k1c, map_rms, float(ga), fd, k2, k3))
    print(out["tests"])
    json.dump(out, open(os.path.join(HERE, "nc_ka%s.json" % ("_smoke" if SMOKE else "")), "w", encoding="utf-8"), indent=1)


def stage_worldm(S):
    t0 = time.time()
    ch = S.ch
    cmap = ch.cmap.cpu().numpy()
    w = S.weights(S.var_d)
    sig = np.sqrt(S.var_d + S.var_m)
    with torch.no_grad():
        y_true = ch.sums(ch.mass_truth())[1][S.tb].cpu().numpy()
        pred0 = S.rows()
    yA = y_true + np.random.default_rng(20261250).standard_normal(S.nrow) * sig
    yB = y_true + np.random.default_rng(20261251).standard_normal(S.nrow) * sig
    tB = torch.as_tensor(yB, device=DEV)
    val_null = float(S.chi2(pred0, tB, w))
    val_true = float(S.chi2(torch.as_tensor(y_true, device=DEV), tB, w))
    print("rows %d, groups %d (n - G = %d); held-out chi2 with no fields %.1f, with the true fields %.1f" % (S.nrow, S.G, S.nrow - S.G, val_null, val_true), flush=True)
    out = {"n_rows": S.nrow, "n_minus_G": S.nrow - S.G, "val_null": val_null, "val_true_fields": val_true, "seeds": {}}
    fields = {}
    for seed in (11, 12):
        def log(ell, r, seed=seed):
            r["val"] = float(S.chi2(r["pred"], tB, w))
            c_f, d_f = T.corr(r["O"], cmap)
            r.update({"corr_fine": c_f, "rms_diff_over_truth": d_f, "corr_binned": T.corr(T.binned_of(r["O"]), T.binned_of(cmap))[0], "E_over_O": e_over_o(r["E"], r["O"])})
            print("  seed %d ELL %-7g train %.1f  held-out %.1f | O against the truth: fine %.3f, 8 x 12 %.4f | rms(E)/rms(O) %.3f   (%.0f s)"
                  % (seed, ell, r["chi2"], r["val"], c_f, r["corr_binned"], r["E_over_O"], time.time() - t0), flush=True)
        p = train_path(S, yA, w, seed, log=log)
        out["seeds"][str(seed)] = {str(e): {k: v for k, v in r.items() if k not in ("pred", "E", "O")} for e, r in p.items()}
        for e, r in p.items():
            fields[(seed, e)] = (r["E"], r["O"])
    val_mean = {e: float(np.mean([out["seeds"][str(s)][str(e)]["val"] for s in (11, 12)])) for e in ELLS}
    best = min(ELLS, key=lambda e: val_mean[e])
    b = [out["seeds"][str(s)][str(best)] for s in (11, 12)]
    d = centred(T.binned_of(fields[(11, best)][1])) - centred(T.binned_of(fields[(12, best)][1]))
    out.update({"best_ell": best, "val_mean": {str(e): v for e, v in val_mean.items()},
                "seed_difference_bin_rms": float(np.sqrt(np.mean(d ** 2)) / np.sqrt(2.0))})
    tests = {"C1": bool(best in (0.25, 0.125)), "C2": bool(min(r["corr_fine"] for r in b) >= 0.90 and max(r["E_over_O"] for r in b) < 0.1),
             "C3": bool(val_mean[best] - val_true < 250.0)}
    out["tests"] = tests
    print("chosen ELL %g: held-out chi2 %.1f (true fields %.1f, no fields %.1f); two seeds' bin-averaged O differ by %.1e (rms)" % (best, val_mean[best], val_true, val_null, out["seed_difference_bin_rms"]))
    print(tests, " %.0f s" % (time.time() - t0))
    np.savez(os.path.join(HERE, "nc_worldm_fields.npz"), cmap=cmap, **{"s%d_ell%g_%s" % (s, e, n): fields[(s, e)][i] for (s, e) in fields for i, n in ((0, "E"), (1, "O"))})
    json.dump(out, open(os.path.join(HERE, "nc_worldm.json"), "w", encoding="utf-8"), indent=1)


def stage_data(S):
    t0 = time.time()
    d = S.dfold
    full = d.sum(axis=0)[S.bins]
    s0f, mean_f, var_f = C.data_rows(full)

    def part(folds):
        s0, mean, _ = C.data_rows(d[list(folds)].sum(axis=0)[S.bins])
        with np.errstate(divide="ignore", invalid="ignore"):
            var = var_f * s0f / s0                      # the full sample's per-pair spread, scaled to the part's size
        ok = (s0 >= 10) & np.isfinite(mean)
        return np.where(ok, mean, 0.0), np.where(ok, var, np.inf), ok
    yA, vA, okA = part(range(8))
    yB, vB, okB = part((8, 9))
    wA, wB = S.weights(vA), S.weights(vB)
    tB = torch.as_tensor(yB, device=DEV)
    with torch.no_grad():
        val_null = float(S.chi2(S.rows(), tB, wB))
    print("rows %d (in the train part %d, in the held-out part %d); held-out chi2 with no fields %.1f" % (S.nrow, int(okA.sum()), int(okB.sum()), val_null), flush=True)
    out = {"n_rows": S.nrow, "n_rows_heldout": int(okB.sum()), "val_null": val_null, "path": {}}

    def log(ell, r):
        r["val"] = float(S.chi2(r["pred"], tB, wB))
        r["E_over_O"] = e_over_o(r["E"], r["O"])
        print("  ELL %-7g train %.1f  held-out %.1f | rms(E)/rms(O) %.3f | rms of O (phi-mean removed) %.2e   (%.0f s)"
              % (ell, r["chi2"], r["val"], r["E_over_O"], float(np.sqrt(np.mean(centred(r["O"]) ** 2))), time.time() - t0), flush=True)
    p = train_path(S, yA, wA, 11, log=log)
    out["path"] = {str(e): {k: v for k, v in r.items() if k not in ("pred", "E", "O")} for e, r in p.items()}
    best = min(ELLS, key=lambda e: p[e]["val"])
    out["best_ell"] = best
    # all the data at the chosen ELL, two seeds
    wF = S.weights(var_f)
    fin = {}
    for seed in (11, 12):
        r = train_path(S, mean_f, wF, seed, ells=(best,))[best]
        fin[seed] = r
        print("  all data, ELL %g, seed %d: chi2 %.1f (rows %d, groups %d), bin prior %.1f, smoothness %.1f, rms(E)/rms(O) %.3f   (%.0f s)"
              % (best, seed, r["chi2"], S.nrow, S.G, r["prior"], r["smooth"], e_over_o(r["E"], r["O"]), time.time() - t0), flush=True)
    with torch.no_grad():
        chi_null = float(S.chi2(S.rows(), torch.as_tensor(mean_f, device=DEV), wF))
    ma = json.load(open(os.path.join(PROBES, "2026-12-03_phi_map", "map_analysis.json"), encoding="utf-8"))
    ref = ma["against_model_without_map"]["odd_harmonics"]
    c_ref, s_ref = np.array([r["cos1"] for r in ref]), np.array([r["sin1"] for r in ref])
    e_ref = np.array([r["e_cos1"] for r in ref])
    Ob = {s: T.binned_of(fin[s]["O"]) for s in fin}
    c_net, s_net = harmonic1(centred(Ob[11]))
    c_net2, _ = harmonic1(centred(Ob[12]))
    sol = np.load(os.path.join(PROBES, "2026-12-03_phi_map", "map_solution.npz"))
    # the binned map's error of a bin of O with the phi-mean of its eta bin removed (the rows do not fix that mean)
    cov, T_, nbm = sol["cov"], np.eye(NP) - 1.0 / NP, NE * NP
    sd_bin = np.sqrt(np.array([np.diag(T_ @ cov[nbm + r * NP:nbm + (r + 1) * NP, nbm + r * NP:nbm + (r + 1) * NP] @ T_) for r in range(NE)]))
    dseed = np.abs(centred(Ob[11]) - centred(Ob[12])) / np.sqrt(2.0)
    spread = float(np.median(dseed / sd_bin))
    print("  cos amplitude of O per eta bin (x1e3): network %s" % " ".join("%+.2f" % (1e3 * v) for v in c_net))
    print("                                    binned map %s" % " ".join("%+.2f" % (1e3 * v) for v in c_ref))
    print("  sin amplitude of O per eta bin (x1e3): network %s" % " ".join("%+.2f" % (1e3 * v) for v in s_net))
    print("                                    binned map %s" % " ".join("%+.2f" % (1e3 * v) for v in s_ref))
    inner6 = [1, 2, 3, 4, 5, 6]
    tests = {"D1": bool(best in (0.25, 0.125)),
             "D2": bool(np.all(np.sign(c_net) == np.sign(c_ref)) and np.all(np.abs(c_net - c_ref)[inner6] < 1e-3)),
             "D3": bool(spread < 0.3), "D4": bool(0.95 < p[best]["val"] / max(1, int(okB.sum())) < 1.25)}
    out.update({"chi2_all_data": {str(s): fin[s]["chi2"] for s in fin}, "chi2_all_data_no_fields": chi_null,
                "E_over_O": {str(s): e_over_o(fin[s]["E"], fin[s]["O"]) for s in fin}, "cos1_network": c_net.tolist(), "cos1_network_seed12": c_net2.tolist(),
                "sin1_network": s_net.tolist(), "cos1_binned_map": c_ref.tolist(), "sin1_binned_map": s_ref.tolist(), "cos1_binned_error": e_ref.tolist(),
                "seed_spread_bin_over_error_median": spread, "heldout_chi2_per_row": p[best]["val"] / max(1, int(okB.sum())), "tests": tests})
    print("chosen ELL %g ; all data: chi2 %s against %.1f with no fields ; two seeds' bin-averaged O: %.2f of the binned map's bin error ; held-out chi2 per row %.3f"
          % (best, " ".join("%.1f" % fin[s]["chi2"] for s in fin), chi_null, spread, out["heldout_chi2_per_row"]))
    print(tests, " %.0f s" % (time.time() - t0))
    np.savez(os.path.join(HERE, "nc_data_fields.npz"), **{"s%d_%s" % (s, n): fin[s][n] for s in fin for n in ("E", "O")},
             **{"path_ell%g_%s" % (e, n): p[e][n] for e in p for n in ("E", "O")})
    json.dump(out, open(os.path.join(HERE, "nc_data_run.json"), "w", encoding="utf-8"), indent=1)


def main():
    S = Setup()
    {"ka": stage_ka, "worldm": stage_worldm, "data": stage_data}[STAGE](S)


if __name__ == "__main__":
    main()
