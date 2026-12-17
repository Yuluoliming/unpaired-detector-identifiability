# -*- coding: utf-8 -*-
"""Feasibility sandbox of the network route: a small network learns the per-muon map from unpaired Z rows.

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.  Defaults are Fable's proposals, not decisions.

What is trained.  Two fields of a muon's own (eta, phi), as one small network:
    E(eta, phi)   charge-even shift of the residual;      O(eta, phi)   charge-odd shift, entering as q (pT / 45) O.
Inputs: eta / 2.4, sin and cos of k pi eta / 2.4 (k = 1..3), cos and sin of k phi (k = 1..4); three hidden layers of 64
(SiLU); outputs scaled by 2e-3 (E) and 5e-3 (O).  About 9,600 weights.  The charge structure and the pT factor are
written into the formula, not learned.

How.  The model's rows are the base model's (kernel WITHOUT the simulated map) plus the linear response of
map_analyse.py, evaluated pair by pair:  row mean shift = D_g / 2 x weighted average over the row's pairs of
(E+ + f+ O+ + E- - f- O-), with every muon's field taken at its own generator (eta, phi).  Loss = chi2 of the 3,985 Z
rows (a free offset per group, the data's row errors) + a Gaussian prior on the fields' averages over the 8 x 12 bins
of map_analyse.py (scale 2e-3 for E, 2e-3 / 8e-3 for O inside / beyond |eta| 1.2): the same prior as the binned map,
so the two can be compared.  Adam (600 steps, cosine), then L-BFGS (up to 400 iterations), on every second of the extracted pairs (one pair in
ten of the pool): shortened before the first full run, when one step on all extracted pairs was timed at 0.15 s.

Worlds.  M0: pseudo-rows = (model with the simulated map) - (model without), no noise; the truth is cmap.
         M1: M0 plus one draw of noise at the data's size.      D: the real data's rows against the base.
Seeds (initialisations): three for M0 and D, five for M1.

Known answer KN2 (written before the run): with the network replaced by the binned map's own world-M solution
(piecewise constant per bin, evaluated at each muon), the pair-by-pair row predictions agree with the binned design
A x of map_analyse.py: rms of the difference below 5 percent of the rms of A x.  (Differences left: the field is taken
at generator eta, phi here and the bins there are reconstructed ones; pT enters pair by pair here, by row there.)
Predictions (written before the run, 2026-12-03; probability):
  P1 (0.7)  M0: the network leaves less than 3 percent of the rows' chi2, and its O correlates with cmap on the
            48 x 96 grid (phi-mean of each eta row removed) above 0.95.
  P2 (0.6)  M0: that correlation is higher than the binned map's own (its 8 x 12 solution spread over the fine grid).
  P3 (0.6)  M1: over five seeds, the spread of the bin-averaged O is below 0.3 of the binned map's error per bin
            (median over bins): at the resolution the rows fix, the answer does not depend on the initialisation.
  P4 (0.5)  M1: on the fine grid the spread exceeds 0.3 of that error in more than a fifth of the grid points:
            below the rows' resolution the network's own smoothness decides, and it depends on the seed.
  P5 (0.6)  D: the network's chi2 is within 5 percent of the binned map's with the same prior.
usage: python -B nw_train.py -> nw_train.json, nw_fields.npz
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
ROOT = os.path.dirname(PROBES)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_phi_map"))
import map_analyse as M  # noqa: E402

CACHE = "D:/otus_program_data/probe_cache/phi_network_2026-12-03/z_pairs_B0.npz"
DEV = torch.device("cuda")
NE, NP, NB = M.NE, M.NP, M.NB
SC_E, SC_O = 2e-3, 5e-3
SEEDS = {"M0": (11, 12, 13), "M1": (11, 12, 13, 14, 15), "D": (11, 12, 13)}
STEPS, LBFGS_ITERS, PAIR_STRIDE = 600, 400, 2      # shortened before the first full run: one step costs 0.15 s on all pairs


def feats(eta, phi):
    x = eta / 2.4
    cols = [x]
    for k in (1, 2, 3):
        cols += [torch.sin(np.pi * k * x), torch.cos(np.pi * k * x)]
    for k in (1, 2, 3, 4):
        cols += [torch.cos(k * phi), torch.sin(k * phi)]
    return torch.stack(cols, dim=1)


class Net(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(int(seed))
        self.layers = torch.nn.ModuleList([torch.nn.Linear(a, b) for a, b in ((15, 64), (64, 64), (64, 64), (64, 2))])
        for lay in self.layers:
            torch.nn.init.normal_(lay.weight, std=1.0 / np.sqrt(lay.in_features), generator=g)
            torch.nn.init.zeros_(lay.bias)
        with torch.no_grad():
            self.layers[-1].weight.mul_(0.1)

    def forward(self, eta, phi):
        h = feats(eta, phi)
        for lay in self.layers[:-1]:
            h = torch.nn.functional.silu(lay(h))
        o = self.layers[-1](h)
        return SC_E * o[:, 0], SC_O * o[:, 1]


class Problem:
    """Rows, pairs and the grid on the device."""

    def __init__(self):
        R = M.Rows()
        self.R = R
        binid = ((R.iep * NP + R.jp) * NE + R.ien) * NP + R.jn
        lut = np.full(NE * NP * NE * NP, -1, dtype=np.int64)
        lut[binid] = np.arange(R.n)
        z = np.load(CACHE)
        rid = lut[z["row"].astype(np.int64)]
        ok = (rid >= 0) & (np.arange(rid.size) % PAIR_STRIDE == 0)
        f32 = lambda k: torch.as_tensor(z[k][ok], device=DEV, dtype=torch.float32)
        self.rid = torch.as_tensor(rid[ok], device=DEV)
        self.w = f32("w")
        self.ep, self.pp, self.fp, self.en, self.pn, self.fn = (f32(k) for k in ("eta_p", "phi_p", "f_p", "eta_n", "phi_n", "f_n"))
        t64 = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=DEV)
        self.nrow = R.n
        self.wsum = torch.zeros(R.n, dtype=torch.float64, device=DEV).index_add_(0, self.rid, self.w.double())
        self.have = (self.wsum > 0)
        self.Dg, self.wr, self.grp = t64(R.Dg), t64(R.w), torch.as_tensor(R.g, device=DEV)
        self.G = R.G
        # fine grid (the simulated map's own) and the 8 x 12 bins it falls into
        eta_c = -2.4 + (np.arange(48) + 0.5) * 0.1
        phi_c = -np.pi + (np.arange(96) + 0.5) * (2 * np.pi / 96)
        ee, pp = np.meshgrid(eta_c, phi_c, indexing="ij")
        self.g_eta = torch.as_tensor(ee.reshape(-1), device=DEV, dtype=torch.float32)
        self.g_phi = torch.as_tensor(pp.reshape(-1), device=DEV, dtype=torch.float32)
        self.scale_E = torch.full((NE, NP), 2e-3, dtype=torch.float64, device=DEV)
        self.scale_O = t64(np.repeat(np.where(M.INNER, 2e-3, 8e-3)[:, None], NP, axis=1))

    def demean(self, v):
        sw = torch.zeros(self.G, dtype=torch.float64, device=DEV).index_add_(0, self.grp, self.wr)
        m = torch.zeros(self.G, dtype=torch.float64, device=DEV).index_add_(0, self.grp, self.wr * v) / sw
        return v - m[self.grp]

    def rows_of(self, net):
        Ep, Op = net(self.ep, self.pp)
        En, On = net(self.en, self.pn)
        per_pair = (self.w * (Ep + self.fp * Op + En - self.fn * On)).double()
        s = torch.zeros(self.nrow, dtype=torch.float64, device=DEV).index_add_(0, self.rid, per_pair)
        return 0.5 * self.Dg * s / torch.clamp(self.wsum, min=1e-30)

    def grid_fields(self, net):
        E, O = net(self.g_eta, self.g_phi)
        return E.double().reshape(48, 96), O.double().reshape(48, 96)

    def loss(self, net, yd):
        pred = self.demean(self.rows_of(net))
        chi = torch.sum(self.wr * (yd - pred) ** 2)
        E, O = self.grid_fields(net)
        Eb, Ob = E.reshape(NE, 6, NP, 8).mean(dim=(1, 3)), O.reshape(NE, 6, NP, 8).mean(dim=(1, 3))
        prior = torch.sum((Eb / self.scale_E) ** 2) + torch.sum((Ob / self.scale_O) ** 2)
        return chi, prior


def train(P, y, seed, steps=STEPS):
    torch.manual_seed(int(seed))
    net = Net(seed).to(DEV)
    yd = P.demean(torch.as_tensor(y, device=DEV, dtype=torch.float64))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        chi, prior = P.loss(net, yd)
        (chi + prior).backward()
        opt.step()
        sched.step()
    lb = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=LBFGS_ITERS, history_size=50, tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def closure():
        lb.zero_grad(set_to_none=True)
        c_, p_ = P.loss(net, yd)
        (c_ + p_).backward()
        return c_ + p_
    lb.step(closure)
    with torch.no_grad():
        chi, prior = P.loss(net, yd)
        E, O = P.grid_fields(net)
    return float(chi), float(prior), E.cpu().numpy(), O.cpu().numpy(), float(torch.sum(P.wr * yd * yd))


def binned_of(a):
    return a.reshape(NE, 6, NP, 8).mean(axis=(1, 3))


def corr(a, b):
    a, b = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b))), float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b * b)))


def main():
    t0 = time.time()
    P = Problem()
    R = P.R
    cmap = np.load(os.path.join(ROOT, r"D:\otus_program_data\otus_fastsim\artifacts", "b0s_contwidth_v1.npz"))["cmap"].astype(float)
    out = {"label": "probe, sandbox; numbers not to be quoted", "n_pairs": int(P.w.numel()), "n_rows": R.n,
           "n_rows_with_pairs": int(P.have.sum()), "n_weights": int(sum(p.numel() for p in Net(0).parameters()))}
    print("pairs %d, rows %d (with pairs %d), weights %d" % (out["n_pairs"], R.n, out["n_rows_with_pairs"], out["n_weights"]))

    # ---- KN2: the binned map's world-M solution, evaluated pair by pair
    y_m = R.cols["lam"]
    fb = R.fit(R.Amap, y=y_m)
    Eb, Ob = fb["x"][:NB].reshape(NE, NP), fb["x"][NB:].reshape(NE, NP)

    class Binned:
        def __call__(self, eta, phi):
            ie = torch.clamp(torch.floor((eta + 2.4) / 0.6).long(), 0, NE - 1)
            jp = torch.clamp(torch.floor((phi + np.pi) / (np.pi / 6.0)).long(), 0, NP - 1)
            return (torch.as_tensor(Eb, device=DEV, dtype=torch.float32)[ie, jp], torch.as_tensor(Ob, device=DEV, dtype=torch.float32)[ie, jp])
    with torch.no_grad():
        mine = P.rows_of(Binned()).cpu().numpy()
    ref = R.Amap @ fb["x"]
    kn2 = float(np.sqrt(np.mean((mine - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))
    print("KN2: pair-by-pair rows against the binned design, rms difference / rms = %.3f" % kn2)
    Ob_fine = np.repeat(np.repeat(Ob, 6, axis=0), 8, axis=1)
    c_b, r_b = corr(Ob_fine, cmap)
    sd_bin = np.sqrt(np.clip(np.diag(fb["cov"]), 0, None))[NB:].reshape(NE, NP)
    T_ = np.eye(NP) - 1.0 / NP
    sd_bin_c = np.sqrt(np.array([np.diag(T_ @ fb["cov"][NB + r * NP:NB + (r + 1) * NP, NB + r * NP:NB + (r + 1) * NP] @ T_) for r in range(NE)]))
    out["binned_reference"] = {"corr_fine": c_b, "rms_diff_over_truth": r_b, "chi2_left_over_null": fb["chi2"] / fb["chi2_null"],
                               "median_bin_error": float(np.median(sd_bin_c))}
    print("binned map on M0: chi2 left / null %.4f ; its O on the fine grid against cmap: correlation %.4f, rms difference / rms truth %.3f ; median error of a bin (phi-mean removed) %.2e"
          % (fb["chi2"] / fb["chi2_null"], c_b, r_b, np.median(sd_bin_c)))

    rng = np.random.default_rng(20261236)
    worlds = {"M0": y_m, "M1": y_m + rng.standard_normal(R.n) * np.sqrt(R.e2), "D": R.y + R.cols["lam"]}
    fields = {}
    for wname, y in worlds.items():
        runs = []
        seeds = SEEDS[wname]
        for seed in seeds:
            chi, prior, E, O, chi_null = train(P, y, seed)
            runs.append({"seed": seed, "chi2": chi, "prior": prior, "chi2_null": chi_null})
            fields[(wname, seed)] = (E, O)
            print("  %s seed %d: chi2 %.1f (null %.1f, left %.4f), prior %.1f   %.0f s" % (wname, seed, chi, chi_null, chi / chi_null, prior, time.time() - t0), flush=True)
        Os = np.stack([fields[(wname, s)][1] for s in seeds])
        Es = np.stack([fields[(wname, s)][0] for s in seeds])
        Oc = Os - Os.mean(axis=2, keepdims=True)                     # phi-mean of each eta row removed
        sp_fine = Oc.std(axis=0, ddof=1)
        Ob_s = np.stack([binned_of(o) for o in Os])
        Ob_c = Ob_s - Ob_s.mean(axis=2, keepdims=True)
        sp_bin = Ob_c.std(axis=0, ddof=1)
        rec = {"runs": runs, "chi2_mean": float(np.mean([r["chi2"] for r in runs])),
               "seed_spread_bin_over_error_median": float(np.median(sp_bin / sd_bin_c)),
               "seed_spread_bin_over_error_max": float(np.max(sp_bin / sd_bin_c)),
               "seed_spread_fine_share_above_0p3": float(np.mean(sp_fine / np.repeat(np.repeat(sd_bin_c, 6, axis=0), 8, axis=1) > 0.3)),
               "seed_spread_fine_rms": float(np.sqrt(np.mean(sp_fine ** 2))), "seed_spread_bin_rms": float(np.sqrt(np.mean(sp_bin ** 2))),
               "rms_E_over_rms_O": float(np.sqrt(np.mean((Es - Es.mean(axis=2, keepdims=True)) ** 2)) / np.sqrt(np.mean(Oc ** 2)))}
        if wname.startswith("M"):
            cs = [corr(fields[(wname, s)][1], cmap) for s in seeds]
            inner = np.abs(-2.4 + (np.arange(48) + 0.5) * 0.1) < 1.2
            rec.update({"corr_fine": [c[0] for c in cs], "rms_diff_over_truth": [c[1] for c in cs],
                        "corr_fine_inner": [corr(fields[(wname, s)][1][inner], cmap[inner])[0] for s in seeds],
                        "corr_fine_outer": [corr(fields[(wname, s)][1][~inner], cmap[~inner])[0] for s in seeds],
                        "corr_binned": [corr(binned_of(fields[(wname, s)][1]), binned_of(cmap))[0] for s in seeds]})
            print("  %s: O against cmap on the fine grid: correlation %s (inside |eta| 1.2 %s, beyond %s); rms difference / rms truth %s; at 8 x 12: %s"
                  % (wname, " ".join("%.4f" % v for v in rec["corr_fine"]), " ".join("%.3f" % v for v in rec["corr_fine_inner"]),
                     " ".join("%.3f" % v for v in rec["corr_fine_outer"]), " ".join("%.3f" % v for v in rec["rms_diff_over_truth"]),
                     " ".join("%.4f" % v for v in rec["corr_binned"])))
        print("  %s: seed spread of the bin-averaged O / binned map's bin error: median %.2f, max %.2f ; on the fine grid: share of points above 0.3 of that error %.2f ; rms(E) / rms(O) %.3f"
              % (wname, rec["seed_spread_bin_over_error_median"], rec["seed_spread_bin_over_error_max"], rec["seed_spread_fine_share_above_0p3"], rec["rms_E_over_rms_O"]))
        out[wname] = rec
    # the data world against the binned map with the same prior (ridge on the bin values)
    yD = worlds["D"]
    Aw, yw = R.white(R.Amap, yD)
    Pm = np.diag(1.0 / M.SCALE ** 2)
    xr = np.linalg.solve(Aw.T @ Aw + Pm, Aw.T @ yw)
    chi_ridge = float(np.sum((yw - Aw @ xr) ** 2))
    out["D"]["binned_same_prior_chi2"] = chi_ridge
    out["D"]["binned_same_prior_penalty"] = float(xr @ Pm @ xr)
    print("  D: binned map with the same prior: chi2 %.1f (penalty %.1f); network mean %.1f" % (chi_ridge, out["D"]["binned_same_prior_penalty"], out["D"]["chi2_mean"]))
    m0, m1, d = out["M0"], out["M1"], out["D"]
    tests = {"KN2": bool(kn2 < 0.05),
             "P1": bool(max(r["chi2"] / r["chi2_null"] for r in m0["runs"]) < 0.03 and min(m0["corr_fine"]) > 0.95),
             "P2": bool(np.mean(m0["corr_fine"]) > c_b), "P3": bool(m1["seed_spread_bin_over_error_median"] < 0.3),
             "P4": bool(m1["seed_spread_fine_share_above_0p3"] > 0.2), "P5": bool(abs(d["chi2_mean"] / chi_ridge - 1.0) < 0.05)}
    out["KN2"], out["tests"], out["wall_s"] = kn2, tests, time.time() - t0
    print("\n", tests, " %.0f s" % (time.time() - t0))
    np.savez(os.path.join(HERE, "nw_fields.npz"), cmap=cmap, binned_O_M0=Ob, **{"%s_%d_%s" % (w, s, n): fields[(w, s)][i] for (w, s) in fields for i, n in ((0, "E"), (1, "O"))})
    with open(os.path.join(HERE, "nw_train.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
