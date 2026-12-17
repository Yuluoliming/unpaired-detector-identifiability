# -*- coding: utf-8 -*-
"""Fifth run of the network sandbox: what does it cost NOT to write the muon's structure into the formula?

Label: probe, sandbox; my check (Fable).  Closed world (world M), no real data.  Numbers not to be quoted.

Ziqing 2026-12-03: the framework should take other experiments too (two electrons, two protons); "这些依赖写进去会不会
把网络钉死在 muon 上?"  Design answer: the structure is not part of the network; it is a TERM TABLE that is handed
to it.  A term is (a known kinematic factor) x (a field of the particle's eta, phi that the network learns):
    shift of one particle = sum over terms of  factor_k(charge, pT) x F_k(eta, phi).
The muon table has two terms for the peak position: ("E", factor 1) and ("O", factor q pT / 45).  Another particle
gets another table (and its own kernel); the network, the loss, the priors and the training are the same code.
This script measures, in world M (truth: O = the simulated map, E = 0, exactly proportional to pT), what is lost when
less is written into the table:
  structured   the muon table (run 3's result at ELL = 0.25 is the reference: held-out chi2 3,765)
  power        ("E", 1) and ("O", q (pT/45)^p) with the power p LEARNED, started at 0 (no pT dependence)
  generic      one term, factor 1, and the network gets the charge and ln(pT/45) as two extra inputs: it must find the
               charge-odd part and its pT dependence by itself
All at ELL = 0.25, the same training copy and held-out copy as run 3, two seeds.  For the generic network the priors
are put on its values at pT = 30, 45, 60 GeV for both charges (scale: E and O scales in quadrature).

Written before the run (2026-12-03; probability):
  G1 (0.6)  power: p comes out between 0.7 and 1.3 in both seeds (the Z's rows span pT/45 from 0.4 to 1.6).
  G2 (0.6)  generic: held-out chi2 within 60 of the structured network's (3,765), and its charge-odd part at 45 GeV
            correlates with the truth above 0.85 on the fine grid.
  G3 (0.5)  generic: the charge-odd part at 60 GeV is NOT 60/30 = 2 times the one at 30 GeV to within 20 percent
            (slope outside 1.6 to 2.4): the pT dependence is not fixed by the Z rows alone.
  G4 (0.6)  generic: the two seeds' bin-averaged charge-odd part at 45 GeV differ by less than 0.3 of the bin error.
usage: python -B nw_generic.py -> nw_generic.json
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
import nw_train as T  # noqa: E402
import nw_smooth as S  # noqa: E402

M, DEV, NE, NP, NB = T.M, T.DEV, T.NE, T.NP, T.M.NB
ELL, SEEDS = 0.25, (11, 12)
PT_PRIOR = (30.0, 45.0, 60.0)


class Generic(torch.nn.Module):
    """F(charge, ln(pT/45), eta, phi): no parity and no pT law written in."""

    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(int(seed))
        self.layers = torch.nn.ModuleList([torch.nn.Linear(a, b) for a, b in ((17, 64), (64, 64), (64, 64), (64, 1))])
        for lay in self.layers:
            torch.nn.init.normal_(lay.weight, std=1.0 / np.sqrt(lay.in_features), generator=g)
            torch.nn.init.zeros_(lay.bias)
        with torch.no_grad():
            self.layers[-1].weight.mul_(0.1)

    def shift(self, q, f, eta, phi):
        h = torch.cat([T.feats(eta, phi), q[:, None], torch.log(f)[:, None]], dim=1)
        for lay in self.layers[:-1]:
            h = torch.nn.functional.silu(lay(h))
        return T.SC_O * self.layers[-1](h)[:, 0]


class Power(torch.nn.Module):
    """The muon table with the power of pT learned: E + q (pT/45)^p O."""

    def __init__(self, seed):
        super().__init__()
        self.net = T.Net(seed)
        self.p = torch.nn.Parameter(torch.zeros(()))

    def shift(self, q, f, eta, phi):
        E, O = self.net(eta, phi)
        return E + q * torch.pow(f, self.p) * O


def rows_of(P, model):
    one = torch.ones_like(P.fp)
    sp = model.shift(one, P.fp, P.ep, P.pp)
    sn = model.shift(-one, P.fn, P.en, P.pn)
    per_pair = (P.w * (sp + sn)).double()
    s = torch.zeros(P.nrow, dtype=torch.float64, device=DEV).index_add_(0, P.rid, per_pair)
    return 0.5 * P.Dg * s / torch.clamp(P.wsum, min=1e-30)


def grid_EO(P, model, pt):
    """Charge-even and charge-odd parts on the fine grid at one pT, in the structured network's convention
    (O is what multiplies q pT / 45)."""
    f = torch.full_like(P.g_eta, pt / 45.0)
    one = torch.ones_like(P.g_eta)
    a, b = model.shift(one, f, P.g_eta, P.g_phi), model.shift(-one, f, P.g_eta, P.g_phi)
    return (0.5 * (a + b)).double().reshape(48, 96), (0.5 * (a - b) / (pt / 45.0)).double().reshape(48, 96)


def penalties(P, model, ell):
    eta_c = -2.4 + (np.arange(48) + 0.5) * 0.1
    sO = torch.as_tensor(np.where(np.abs(eta_c) < 1.2, 2e-3, 8e-3), device=DEV, dtype=torch.float64)[:, None]
    sE = torch.full_like(sO, 2e-3)
    le, lp, de, dp = 0.6 * ell, (np.pi / 6.0) * ell, 0.1, 2.0 * np.pi / 96.0
    prior = smooth = 0.0
    pts = PT_PRIOR if isinstance(model, Generic) else (45.0,)
    for pt in pts:
        E, O = grid_EO(P, model, pt)
        Eb, Ob = E.reshape(NE, 6, NP, 8).mean(dim=(1, 3)), O.reshape(NE, 6, NP, 8).mean(dim=(1, 3))
        prior = prior + (torch.sum((Eb / P.scale_E) ** 2) + torch.sum((Ob / P.scale_O) ** 2)) / len(pts)
        for F, s in ((E, sE), (O, sO)):
            s_mid = 0.5 * (s[1:] + s[:-1])
            smooth = smooth + (torch.sum(((F[1:] - F[:-1]) / (s_mid * de / le)) ** 2) + torch.sum(((F - torch.roll(F, 1, dims=1)) / (s * dp / lp)) ** 2)) / len(pts)
    return prior, smooth


def fit(P, model, y):
    yd = P.demean(torch.as_tensor(y, device=DEV, dtype=torch.float64))

    def total():
        chi = torch.sum(P.wr * (yd - P.demean(rows_of(P, model))) ** 2)
        pr, sm = penalties(P, model, ELL)
        return chi, pr, sm
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=T.STEPS, eta_min=1e-4)
    for _ in range(T.STEPS):
        opt.zero_grad(set_to_none=True)
        c_, p_, s_ = total()
        (c_ + p_ + s_).backward()
        opt.step()
        sched.step()
    lb = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=T.LBFGS_ITERS, history_size=50, tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def closure():
        lb.zero_grad(set_to_none=True)
        c_, p_, s_ = total()
        (c_ + p_ + s_).backward()
        return c_ + p_ + s_
    lb.step(closure)
    with torch.no_grad():
        c_, p_, s_ = total()
        pred = P.demean(rows_of(P, model))
    return float(c_), pred


def main():
    t0 = time.time()
    P = T.Problem()
    R = P.R
    cmap = np.load(os.path.join(T.ROOT, r"D:\otus_program_data\otus_fastsim\artifacts", "b0s_contwidth_v1.npz"))["cmap"].astype(float)
    y_m, sig = R.cols["lam"], np.sqrt(R.e2)
    yA = y_m + np.random.default_rng(20261236).standard_normal(R.n) * sig
    yB = y_m + np.random.default_rng(20261237).standard_normal(R.n) * sig
    ydB = P.demean(torch.as_tensor(yB, device=DEV, dtype=torch.float64))
    fb = R.fit(R.Amap, y=y_m)
    T_ = np.eye(NP) - 1.0 / NP
    sd_bin_c = np.sqrt(np.array([np.diag(T_ @ fb["cov"][NB + r * NP:NB + (r + 1) * NP, NB + r * NP:NB + (r + 1) * NP] @ T_) for r in range(NE)]))
    out = {"label": "probe, sandbox; closed world", "ell": ELL, "reference_structured_val": 3764.8, "variants": {}}
    for name, cls in (("power", Power), ("generic", Generic)):
        runs, O45 = [], []
        for seed in SEEDS:
            torch.manual_seed(int(seed))
            model = cls(seed).to(DEV)
            chi, pred = fit(P, model, yA)
            val = float(torch.sum(P.wr * (ydB - pred) ** 2))
            with torch.no_grad():
                E45, O45_ = (a.cpu().numpy() for a in grid_EO(P, model, 45.0))
                O30, O60 = grid_EO(P, model, 30.0)[1].cpu().numpy(), grid_EO(P, model, 60.0)[1].cpu().numpy()
            c = lambda a: a - a.mean(axis=1, keepdims=True)
            # slope of (q-odd shift at 60 GeV) on (q-odd shift at 30 GeV): the truth is 2
            s30, s60 = c(O30) * (30.0 / 45.0), c(O60) * (60.0 / 45.0)
            slope = float(np.sum(s60 * s30) / np.sum(s30 * s30))
            rec = {"seed": seed, "chi2_train": chi, "chi2_val": val, "corr_fine_O45": T.corr(O45_, cmap)[0], "rms_diff_over_truth": T.corr(O45_, cmap)[1],
                   "corr_binned_O45": T.corr(T.binned_of(O45_), T.binned_of(cmap))[0],
                   "rms_E_over_rms_O": float(np.sqrt(np.mean(c(E45) ** 2)) / np.sqrt(np.mean(c(O45_) ** 2))), "odd_shift_60_over_30": slope}
            if name == "power":
                rec["p"] = float(model.p.detach())
            runs.append(rec)
            O45.append(T.binned_of(O45_))
            print("  %-8s seed %d: train %.1f  held-out %.1f | O at 45 GeV against the truth: fine %.3f, 8 x 12 %.4f | rms(E)/rms(O) %.3f | odd shift at 60 GeV / at 30 GeV %.2f (truth 2)%s   %.0f s"
                  % (name, seed, chi, val, rec["corr_fine_O45"], rec["corr_binned_O45"], rec["rms_E_over_rms_O"], slope,
                     "" if name != "power" else " | p = %.3f" % rec["p"], time.time() - t0), flush=True)
        d = (O45[0] - O45[0].mean(axis=1, keepdims=True)) - (O45[1] - O45[1].mean(axis=1, keepdims=True))
        out["variants"][name] = {"runs": runs, "seed_spread_bin_over_error_median": float(np.median(np.abs(d) / np.sqrt(2.0) / sd_bin_c))}
        print("  %-8s two seeds' bin-averaged O at 45 GeV: %.2f of the bin error" % (name, out["variants"][name]["seed_spread_bin_over_error_median"]), flush=True)
    pw, ge = out["variants"]["power"], out["variants"]["generic"]
    tests = {"G1": bool(all(0.7 < r["p"] < 1.3 for r in pw["runs"])),
             "G2": bool(all(abs(r["chi2_val"] - 3764.8) < 60 for r in ge["runs"]) and all(r["corr_fine_O45"] > 0.85 for r in ge["runs"])),
             "G3": bool(all(not (1.6 < r["odd_shift_60_over_30"] < 2.4) for r in ge["runs"])),
             "G4": bool(ge["seed_spread_bin_over_error_median"] < 0.3)}
    out["tests"], out["wall_s"] = tests, time.time() - t0
    print("\n", tests, " %.0f s" % (time.time() - t0))
    with open(os.path.join(HERE, "nw_generic.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
