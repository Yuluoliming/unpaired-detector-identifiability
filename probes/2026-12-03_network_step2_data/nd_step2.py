# -*- coding: utf-8 -*-
"""Step two of the network route ON DATA: the fields also learn what does not depend on phi (probe; GPU).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.  Data readings are not results.

Ziqing 2026-12-03: "do both, keep p = 1".  The model is ns_step2.py's (closed world, same day):
    r' = c + (1 + K(eta)) (r - c) + E(eta, phi) + q (pT/45) O(eta, phi) - L(eta) / pT      (base: the bare kernel)
with phi rows (version 1's) and GROUP rows (window mean and window variance of each (eta+, eta-, delta-phi) group).
What is new here is everything the data need.  Each choice with its reason (R), source (S), impact (I), check (C):

 1. Window of the group rows: m0 +- n x sigma68 of the group, n = 2 the main reading, 1.5 and 2.5 the controls, the
    frozen window (Z 81-101, J/psi 2.95-3.25) reported next to them.  sigma68 = half the central 68.27 percent
    interval of the MODEL's mass in the group at zero fields, inside the frozen window; rounded to 1 MeV (J/psi) and
    10 MeV (Z); never wider than the frozen window.  Soft edges of 0.025 x the half width (the frozen windows' ratio).
    R: a group row is an absolute number.  The background's leverage on it grows with the half width h as h^3: its
       share goes as h, and its own variance and its mean offset as h^2.  In the J/psi's frozen window the background
       raises the variance by about 90 percent of the signal's; at 2 sigma68 by about 4 percent.
    S: Ziqing 2026-12-03 "kappa: fixed 1.5 / 2 / 2.5 sigma68" (no window chosen by looking at data).
    I: the three windows are all run; the spread between them is reported with every number.
    C: the closed world with a tail (below) says how far a tail of the size the data suggest moves K and L per window.
 2. The phi rows stay exactly version 1's (frozen window, mean only, one free offset per group), with one addition:
    the model's phi-structure is multiplied by (1 - f_g), f_g the background share of the group in the frozen window.
    R: a background pair's mass does not follow the fields (probes/2026-12-03_power_source: 0.10 in the fitted power).
    I: f_g is 0.08 to 0.48 for the J/psi groups (median 0.10) and about 0.02 for the Z.
 3. Background of the group rows: subtracted on the data side.
    Z:     S_k' = S_k(opposite sign) - 1.5 x S_k(same sign), k = 0, 1, 2 (window sums of x^k, x = m - m0).
           R: the Z's side bands are mostly signal (Drell-Yan, line shape), same-sign pairs are a direct sample of the
              rest.  S: 1.5 is the background layer's k of 2026-11-29 (1.27 to 1.61 in five cells) and the mass-shape
              check of 2026-12-03 (1.50).  I, C: runs with 1.0 and 2.0.
    J/psi: a straight line through two opposite-sign side bands, [m0 - 0.26, m0 - 0.17) and [m0 + 0.17, m0 + 0.26):
           S_k' = S_k - [ W_k (N_L + N_H) / (2 D) + W_(k+1) (N_H - N_L) / (2 u D) ],  W_k the window's integral of
           s(x) x^k, D = 0.09 the band width, u = 0.215 the band centre.  THE SAME linear operation is applied to the
           model's own spectrum, so the signal that leaks into the bands (the radiative tail) needs no separate
           correction: T[signal + straight line] = T[signal].
           R: under the J/psi the background is mostly opposite-sign; same-sign pairs need a k per cell of 0.8 to 9.
              The bands lie inside the model cache (2.80-3.40 at B), beyond the widest window by 20 MeV, symmetric
              about m0.  I: a background that is curved (exponential) is over-subtracted by a few percent of itself;
              measured in the closed world (PW1).  C: runs with the subtraction scaled by 0.9 and 1.1.
 4. Errors of a group row: the Poisson covariance of (S_0', S_1', S_2') including the subtracted sample, propagated
    to the mean and the variance; the model's share is the data's variance times (data pairs / model effective pairs).
    Group rows are used when the subtracted count and the model's effective count are both at least 400 (the sample
    variance is then Gaussian to sqrt(8/400) = 0.14 in skewness).
 5. Priors, unknowns, solver: ns_step2.py's, unchanged (correlation length 0.25 as chosen on data in version 1's
    joint training; K 0.15, L 3 MeV).  Not re-chosen with held-out data here.
 6. Reference point of the fixed variances (model's share of the row errors): the twelve-parameter layer at B, as
    version 1.

Stages (ND_STAGE):
  windows  sigma68 per group from the model -> nd_windows.npz               (then run nd_data.py)
  ka       KD0  phi rows on data, the layer at B as the field vector, no dilution: chi2 13,962.96 (Z) and 929.30
                (J/psi), version 1's "no fields" values (nj_data_run.json), each within 0.5.
           KD3  with the frozen window, no subtraction and no dilution this block IS ns_step2.Block2: at half the truth
                vector the three statistics agree to 1e-10 (relative to the largest), the three Jacobians to 1e-8.
  world    closed worlds with background (pseudo-data from the truth = layer at B + simulated map; counts, variances,
           background shares and band counts are the data's):
           KD4  no noise, window n = 2: a world with a straight-line background (J/psi) and same-sign background at
                the assumed k (Z) gives the same scale, K, L (24 numbers) as the world with no background at all, to
                0.2 posterior errors.  (The subtraction is exact for these by construction: this checks the two code
                paths against each other.)
           then the scenarios and three noise replicas (seeds 20261401 + k).
  data     the main run (n = 2) and the controls.
Written before any run (2026-12-03; probability):
  closed world
  PW1 (0.7)  exponential J/psi background, no noise, n = 2: K moves by less than 0.005 in all 8 eta bins and L by less
             than 0.3 MeV, against the straight-line world.
  PW2 (0.6)  Z same-sign factor truly 1.3, assumed 1.5, no noise, n = 2: K moves by less than 0.01 in all 8 bins and
             the scale by less than 3e-5.
  PW3 (0.6)  a J/psi-only low-mass tail (5 percent of the muons lose a relative momentum drawn from an exponential of
             mean 0.02: 3.1 MeV of mean shift and 190 MeV^2 of variance, the size of the data's excess over the model)
             biases K, averaged over the 8 bins, at least twice as much in the frozen window as at n = 2.
  PW4 (0.6)  the same tail biases L (mean absolute value over the bins) by more than 2 MeV in the frozen window and
             by less than half of that at n = 2.
  PW5 (0.6)  three noise replicas, n = 2, straight-line world: the pulls (truth minus estimate in posterior errors) of
             scale, K and L have rms between 0.5 and 1.3 each (24 numbers each).
  data
  PD1 (0.6)  K at n = 2, averaged over the four bins with |eta| < 1.2: between 0.08 and 0.13.
  PD2 (0.6)  K is larger in the frozen window than at n = 2 in at least 6 of the 8 bins.
  PD3 (0.6)  the scale at n = 2: the average of the four bins with |eta| < 1.2 is within 1.5e-4 of the twelve-parameter
             a_g0 = 9.08e-4, and that of the other four within 2.5e-4 of a_g1 = 1.242e-3 (kbase3).
  PD4 (0.55) L at n = 2 is within 2 posterior errors of zero in at least 6 of the 8 bins.
  PD5 (0.6)  chi2 per row of the group rows at the solution, n = 2: Z between 0.8 and 1.5; J/psi above 1.5 (the widths
             the J/psi cells ask for differ with pT, which K(eta) cannot follow).
  PD6 (0.6)  no plateau: |K(n = 2.5) - K(n = 1.5)| exceeds 3 posterior errors in at least 2 of the 4 bins with
             |eta| < 1.2.
  PD7 (0.6)  the phi-structure is version 1's: the fine-grid O of the main run, phi-mean removed per eta row,
             correlates above 0.95 with the joint fine-grid O of version 1 (fields_centred/joint_finegrid.npz).
usage: ND_STAGE=windows|ka|world|data python -B nd_step2.py   (NC_SMOKE=1: the small pools, wiring only)
"""
import contextlib
import json
import os
import sys
import time

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_network_step2"))
os.environ.setdefault("NS_STAGE", "ka")
import ns_step2 as S2  # noqa: E402

NJ, C, CF, DEV, F64 = S2.NJ, S2.C, S2.CF, S2.DEV, S2.F64
NEg, NPg, NG, NBIN, NU, OFF, ELL, CHUNK = S2.NEg, S2.NPg, S2.NG, S2.NBIN, S2.NU, S2.OFF, S2.ELL, S2.CHUNK
SMOKE, TAG = S2.SMOKE, S2.TAG
STAGE = os.environ.get("ND_STAGE", "windows")
NE, NP = 8, 12
NKEY = NE * NE * NP
NSIG = (1.5, 2.0, 2.5)
WNAME = ("frozen", "n1.5", "n2.0", "n2.5")
EDGE = 0.025
BAND_J = (0.17, 0.26)
KSS_Z = 1.5
MIN_S0 = 400.0
ROUND = {"Z": 2, "J": 3}
TAIL = (0.05, 0.02)                      # the tail scenario: fraction of muons, mean of the exponential in relative momentum
T64 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=F64, device=DEV)
TRAP = getattr(np, "trapezoid", None) or np.trapz


def window_moments(a, b, tau, n=4):
    """W_k = integral of s(x) x^k dx, k = 0..n-1, for windows [a, b] with soft edges tau (arrays per group) -> [G, n]."""
    out = np.zeros((a.size, n))
    for g in range(a.size):
        x = np.linspace(a[g] - 14.0 * tau[g], b[g] + 14.0 * tau[g], 8001)
        s = 1.0 / ((1.0 + np.exp(-np.clip((x - a[g]) / tau[g], -700, 700))) * (1.0 + np.exp(-np.clip((b[g] - x) / tau[g], -700, 700))))
        for k in range(n):
            out[g, k] = TRAP(s * x ** k, x)
    return out


class BlockD:
    """One resonance on data: version 1's phi rows (with the background dilution) and background-subtracted group rows."""

    def __init__(self, res, chain=None, with_data=True, var=""):
        cfg = NJ.RES[res]
        self.res, self.m0, self.lo, self.hi, self.tau = res, cfg["m0"], cfg["lo"], cfg["hi"], cfg["tau"]
        self.ch = ch = chain if chain is not None else S2.Chain2(cfg["cache"])
        d = np.load(cfg["data"])["sums"]
        self.dfold = d if cfg["wi"] is None else d[cfg["wi"]]                  # version 1's phi-row sums [fold, row, 6]
        if var:                                                                # a variant of the data sums (nd_data_vtx.py): its window 0 holds the same six sums
            self.dfold = np.load(os.path.join(HERE, "nd_data_%s%s.npz" % (res, var)))["os"][:, :, 0, :6]
        s0d, mean_d, var_d = C.data_rows(self.dfold.sum(axis=0))
        self.G, self.t_on, self.tail = 0, True, None
        R = self.sums("layer")[0]
        s0 = torch.clamp(R[0], min=1e-30)
        neff = (R[0] ** 2 / torch.clamp(R[2], min=1e-300)).cpu().numpy()
        R0 = self.sums(None)[0]
        neff0 = (R0[0] ** 2 / torch.clamp(R0[2], min=1e-300)).cpu().numpy()
        ok = (s0d >= 100) & (neff0 >= 100) & np.isfinite(var_d) & (var_d > 0)  # the valid rows, exactly as ns_step2.Block2
        self.bins = np.flatnonzero(ok)
        self.nrow = int(self.bins.size)
        self.tb = torch.as_tensor(self.bins, device=DEV)
        g, self.G = C.groups_of(self.bins)
        iep, jp, ien, jn = np.unravel_index(self.bins, (NE, NP, NE, NP))
        key = (iep * NE + ien) * NP + (jn - jp) % NP
        self.gkey = np.zeros(self.G, dtype=np.int64)
        self.gkey[g] = key
        assert np.array_equal(self.gkey[g], key) and np.unique(self.gkey).size == self.G
        self.g_np = g
        self.grp = torch.as_tensor(g, device=DEV)
        lut = torch.full((NBIN,), -1, dtype=torch.int64, device=DEV)
        lut[self.tb] = torch.arange(self.nrow, device=DEV)
        self.rid = lut[ch.bin]
        self.gid = torch.where(self.rid >= 0, self.grp[torch.clamp(self.rid, min=0)], torch.full_like(self.rid, -1))
        mean = R[1] / s0
        self.var_m_ref = ((R[4] - 2.0 * mean * R[3] + mean * mean * R[2]) / s0 ** 2)[self.tb]   # the model's share, at the layer
        self.y_r, self.var_d = T64(mean_d[self.bins]), T64(var_d[self.bins])
        self.dil_r = torch.ones(self.nrow, dtype=F64, device=DEV)
        self.fg = np.zeros(self.G)
        self.hw_key = None
        if with_data:
            z = np.load(os.path.join(HERE, "nd_data_%s%s.npz" % (res, var)))
            agg = lambda a: np.stack([np.bincount(g, weights=a[self.bins, k], minlength=self.G) for k in range(a.shape[1])], axis=1)
            self.d_os = np.stack([agg(z["os"].sum(axis=0)[:, wi, :]) for wi in range(4)])      # [window, G, 8]
            self.d_ss = np.stack([agg(z["ss"].sum(axis=0)[:, wi, :]) for wi in range(4)])
            self.d_band = agg(z["band"].sum(axis=0))                                           # [G, 2]: N_L, N_H
            self.hw_key = np.load(os.path.join(HERE, "nd_windows.npz"))["hw_" + res]           # [3, NKEY]
        self.set_window(0)

    # ---------------------------------------------------------------- windows
    def window_of(self, wi):
        if wi == 0:
            return np.full(self.G, self.lo), np.full(self.G, self.hi), np.full(self.G, self.tau)
        h = self.hw_key[wi - 1][self.gkey]
        assert np.isfinite(h).all(), "a valid group without a window"
        return self.m0 - h, self.m0 + h, EDGE * h

    def coef_of(self, wi):
        """Coefficients of N_H and N_L in the side-band subtraction of S_k (k = 0, 1, 2), per group; zeros for the Z."""
        if self.res != "J" or self.G == 0:
            return np.zeros((max(self.G, 1), 3)), np.zeros((max(self.G, 1), 3))
        lo, hi, tau = self.window_of(wi)
        W = window_moments(lo - self.m0, hi - self.m0, tau)
        D, u = BAND_J[1] - BAND_J[0], 0.5 * (BAND_J[0] + BAND_J[1])
        cP, cM = W[:, :3] / (2.0 * D), W[:, 1:4] / (2.0 * u * D)
        return cP + cM, cP - cM

    def set_window(self, wi, t_on=True):
        self.wi, self.t_on = wi, t_on
        lo, hi, tau = self.window_of(wi)
        self.glo, self.ghi, self.gtau = T64(lo), T64(hi), T64(tau)
        cH, cL = self.coef_of(wi)
        self.cH_np, self.cL_np = cH, cL
        self.cH, self.cL = (T64(cH), T64(cL)) if t_on else (T64(0.0 * cH), T64(0.0 * cL))

    # ---------------------------------------------------------------- the model's statistics
    def chunks(self):
        return [slice(a, min(a + CHUNK, self.ch.n)) for a in range(0, self.ch.n, CHUNK)]

    def soft(self, m):
        return torch.sigmoid((m - self.lo) / self.tau) * torch.sigmoid((self.hi - m) / self.tau)

    def soft_g(self, m, gi):
        return torch.sigmoid((m - self.glo[gi]) / self.gtau[gi]) * torch.sigmoid((self.ghi[gi] - m) / self.gtau[gi])

    def vals(self, x, sl):
        if x is None:
            return None
        if isinstance(x, str):
            return self.ch.truth(sl, with_map=(x == "truth"))
        return self.ch.gather(x, sl)

    @contextlib.contextmanager
    def tailed(self, seed):
        """Inside: a fraction TAIL[0] of the muons loses a relative momentum drawn from an exponential of mean TAIL[1]."""
        if seed is None:
            yield
            return
        ch = self.ch
        gen = torch.Generator(device=DEV).manual_seed(int(seed))
        saved = (ch.r_p, ch.r_n)
        new = []
        for r in saved:
            hit = torch.rand(r.shape, generator=gen, device=DEV, dtype=F64) < TAIL[0]
            loss = -TAIL[1] * torch.log(torch.clamp(torch.rand(r.shape, generator=gen, device=DEV, dtype=F64), min=1e-300))
            new.append(r + torch.where(hit, loss, torch.zeros_like(r)))
        ch.r_p, ch.r_n = new
        try:
            yield
        finally:
            ch.r_p, ch.r_n = saved

    def sums(self, x):
        """One pass.  R: per row bin, frozen window: sum ws, ws x, ws^2, ws^2 x, ws^2 x^2.
        Gs: per group, the group window: sum ws x^k (k = 0..4), ws^2.  Bn: per group, the two side bands (J/psi)."""
        ch = self.ch
        R = torch.zeros((5, NBIN), dtype=F64, device=DEV)
        Gs = torch.zeros((6, max(self.G, 1)), dtype=F64, device=DEV)
        Bn = torch.zeros((2, max(self.G, 1)), dtype=F64, device=DEV)
        with torch.no_grad():
            for sl in self.chunks():
                m = ch.mass(self.vals(x, sl), sl)
                xx, b, w = m - self.m0, ch.bin[sl], ch.w[sl]
                wf = w * self.soft(m)
                for a, v in enumerate((wf, wf * xx, wf * wf, wf * wf * xx, wf * wf * xx * xx)):
                    R[a].index_add_(0, b, v)
                if self.G:
                    ok = self.gid[sl] >= 0
                    gi, mo, xo, wo = self.gid[sl][ok], m[ok], xx[ok], w[ok]
                    wg = wo * self.soft_g(mo, gi)
                    for k in range(5):
                        Gs[k].index_add_(0, gi, wg * xo ** k)
                    Gs[5].index_add_(0, gi, wg * wg)
                    if self.res == "J":
                        Bn[0].index_add_(0, gi, wo * ((xo >= -BAND_J[1]) & (xo < -BAND_J[0])).to(F64))
                        Bn[1].index_add_(0, gi, wo * ((xo >= BAND_J[0]) & (xo < BAND_J[1])).to(F64))
        return R, Gs, Bn

    def stats(self, x):
        R, Gs, Bn = self.sums(x)
        s0 = torch.clamp(R[0], min=1e-30)
        mean = R[1] / s0
        var_m = (R[4] - 2.0 * mean * R[3] + mean * mean * R[2]) / s0 ** 2
        S = [Gs[k] - self.cH[:, k] * Bn[1] - self.cL[:, k] * Bn[0] for k in range(3)]
        S0 = torch.clamp(S[0], min=1e-30)
        mu = S[1] / S0
        v = S[2] / S0 - mu * mu
        return {"mean_all": mean, "s0_all": s0, "mean_raw": mean[self.tb], "mean": mean[self.tb] * self.dil_r, "var_m": var_m[self.tb],
                "mu": mu, "v": v, "S0": S0, "neff": Gs[0] ** 2 / torch.clamp(Gs[5], min=1e-300), "Gs": Gs, "Bn": Bn}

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
            xx, b, w = m - self.m0, ch.bin[sl], ch.w[sl]
            rid, gid = self.rid[sl], self.gid[sl]
            ok = rid >= 0
            okf, gi = ok.to(F64), torch.clamp(gid, min=0)
            wf, wg = w * self.soft(m), w * self.soft_g(m, gi)
            dev = xx - st["mu"][gi]
            sA = torch.sum(okf * wf * (xx - st["mean_all"][b]) / st["s0_all"][b])
            sB = torch.sum(okf * wg * dev / st["S0"][gi])
            sC = torch.sum(okf * wg * (dev * dev - st["v"][gi]) / st["S0"][gi])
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
        Jr *= self.dil_r[:, None]
        return st, Jr, Jm, Jv

    def white(self, V, w):
        V2 = V if V.dim() == 2 else V[:, None]
        sw = torch.zeros(self.G, dtype=F64, device=DEV).index_add_(0, self.grp, w)
        m = torch.zeros((self.G, V2.shape[1]), dtype=F64, device=DEV).index_add_(0, self.grp, w[:, None] * V2) / torch.clamp(sw, min=1e-300)[:, None]
        out = (V2 - m[self.grp]) * torch.sqrt(w)[:, None]
        return out if V.dim() == 2 else out[:, 0]

    def chi2(self, st, d):
        return [float(torch.sum(self.white(d["y_r"] - st["mean"], d["w_r"]) ** 2)), float(torch.sum(d["w_mu"] * (d["y_mu"] - st["mu"]) ** 2)),
                float(torch.sum(d["w_v"] * (d["y_v"] - st["v"]) ** 2))]

    # ---------------------------------------------------------------- the data's statistics
    def subtract(self, wi, S, ss=None, band=None, kss=None, bscale=1.0):
        """The background subtraction of the data side.  S [G, 3] window sums of x^k -> S' [G, 3] (numpy)."""
        if self.res == "Z":
            return S - (KSS_Z if kss is None else kss) * ss
        cH, cL = self.coef_of(wi)
        return S - bscale * (cH * band[:, 1:2] + cL * band[:, 0:1])

    def tstat(self, wi, kss=None, bscale=1.0, S=None, band=None):
        """Background-subtracted mean and variance of the data's groups in window wi, with their Poisson variances."""
        os_, ss_ = self.d_os[wi], self.d_ss[wi]
        band = self.d_band if band is None else band
        raw = os_[:, :3] if S is None else S
        Sp = self.subtract(wi, raw, ss_[:, :3], band, kss, bscale)
        Q, Qs = os_[:, 3:], ss_[:, 3:]                                          # sum s^2 x^n, n = 0..4
        Cm = np.zeros((self.G, 3, 3))
        for j in range(3):
            for k in range(3):
                Cm[:, j, k] = Q[:, j + k]
                if self.res == "Z":
                    Cm[:, j, k] += (KSS_Z if kss is None else kss) ** 2 * Qs[:, j + k]
                else:
                    cH, cL = self.coef_of(wi)
                    Cm[:, j, k] += bscale ** 2 * (cH[:, j] * cH[:, k] * band[:, 1] + cL[:, j] * cL[:, k] * band[:, 0])
        with np.errstate(divide="ignore", invalid="ignore"):
            S0 = Sp[:, 0]
            mu, m2 = Sp[:, 1] / S0, Sp[:, 2] / S0
            v = m2 - mu * mu
            gmu = np.stack([-mu, np.ones_like(mu), np.zeros_like(mu)], axis=1) / S0[:, None]
            gv = np.stack([2.0 * mu * mu - m2, -2.0 * mu, np.ones_like(mu)], axis=1) / S0[:, None]
            var_mu = np.einsum("gj,gjk,gk->g", gmu, Cm, gmu)
            var_v = np.einsum("gj,gjk,gk->g", gv, Cm, gv)
        return {"S0": S0, "raw0": raw[:, 0], "mu": mu, "v": v, "var_mu": var_mu, "var_v": var_v}

    def data(self, wi, kss=None, bscale=1.0, dilute=True):
        """Rows of the data for the solve, the group rows in window wi.  Sets the window and the dilution of the block."""
        self.set_window(wi)
        t0 = self.tstat(0, kss, bscale)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.fg = np.clip(np.nan_to_num(1.0 - t0["S0"] / t0["raw0"], nan=0.0), 0.0, 0.9)
        self.dil_r = T64(1.0 - self.fg[self.g_np]) if dilute else torch.ones(self.nrow, dtype=F64, device=DEV)
        t = self.tstat(wi, kss, bscale)
        neff = self.stats("layer")["neff"].cpu().numpy()
        infl = 1.0 + t["S0"] / np.maximum(neff, 1e-300)
        ok = (t["S0"] >= MIN_S0) & (neff >= MIN_S0)
        for k in ("mu", "v", "var_mu", "var_v"):
            ok &= np.isfinite(t[k])
        ok &= (t["var_mu"] > 0) & (t["var_v"] > 0)
        z = lambda a: T64(np.where(ok, a, 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            out = {"y_r": self.y_r, "w_r": 1.0 / (self.var_d + self.var_m_ref), "y_mu": z(t["mu"]), "w_mu": z(1.0 / (t["var_mu"] * infl)),
                   "y_v": z(t["v"]), "w_v": z(1.0 / (t["var_v"] * infl))}
        out["info"] = {"groups_used": int(ok.sum()), "groups": self.G, "signal_pairs": float(t["S0"][ok].sum()), "pairs_in_window": float(t["raw0"][ok].sum()),
                       "background_share_window": float(1.0 - t["S0"][ok].sum() / t["raw0"][ok].sum()),
                       "background_share_frozen": [float(np.min(self.fg)), float(np.median(self.fg)), float(np.max(self.fg))],
                       "model_effective_pairs": float(neff[ok].sum())}
        out["ok"], out["S0"] = ok, t["S0"]
        return out

    def pseudo(self, wi, scn, seed=None, kss_true=None, tail_seed=None):
        """Closed world: rows of the truth (layer at B + map) with the data's counts, variances and background.
        scn: 'none' (no background anywhere), 'line' (straight-line J/psi background, same-sign Z background),
             'exp' (J/psi background exponential through the two bands).  kss_true: the Z's true same-sign factor."""
        real = self.data(wi, dilute=(scn != "none"))
        with self.tailed(tail_seed):
            tr = self.stats("truth")
        Gs, Bn = tr["Gs"].cpu().numpy(), tr["Bn"].cpu().numpy()
        Nsig = np.where(real["ok"], real["S0"], 1.0)
        c = Nsig / tr["S0"].cpu().numpy()                                      # model weights -> data pairs (after subtraction)
        P = (c[None, :] * Gs[:3]).T.copy()                                       # [G, 3] the signal's window sums
        band = (c[None, :] * Bn).T.copy()                                        # [G, 2] the signal that leaks into the bands
        if scn != "none":
            if self.res == "Z":
                P = P + (KSS_Z if kss_true is None else kss_true) * self.d_ss[wi][:, :3]
            else:
                lo, hi, tau = self.window_of(wi)
                D, u = BAND_J[1] - BAND_J[0], 0.5 * (BAND_J[0] + BAND_J[1])
                bkg = np.maximum(self.d_band - band, 0.0)                        # the data's band counts minus the signal's leak
                if scn == "line":
                    cH, cL = self.coef_of(wi)
                    P = P + cH * bkg[:, 1:2] + cL * bkg[:, 0:1]
                else:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        lam = np.clip(np.nan_to_num(np.log(bkg[:, 1] / bkg[:, 0]) / (2.0 * u), nan=0.0, posinf=0.0, neginf=0.0), -8.0, 2.0)
                    for g in range(self.G):
                        xb = np.linspace(-BAND_J[1], -BAND_J[0], 2001)
                        A = bkg[g, 0] / TRAP(np.exp(lam[g] * xb), xb)
                        x = np.linspace(lo[g] - self.m0 - 14.0 * tau[g], hi[g] - self.m0 + 14.0 * tau[g], 8001)
                        s = 1.0 / ((1.0 + np.exp(-np.clip((x - (lo[g] - self.m0)) / tau[g], -700, 700))) * (1.0 + np.exp(-np.clip((hi[g] - self.m0 - x) / tau[g], -700, 700))))
                        for k in range(3):
                            P[g, k] += A * TRAP(s * x ** k * np.exp(lam[g] * x), x)
                band = band + bkg
        # the data-side subtraction, at the assumed settings (a world with no background has no same-sign pairs to subtract)
        t = self.tstat(wi, kss=(0.0 if (scn == "none" and self.res == "Z") else None), S=P, band=band)
        y = {"r": tr["mean_raw"] * self.dil_r, "mu": T64(np.where(real["ok"], t["mu"], 0.0)), "v": T64(np.where(real["ok"], t["v"], 0.0))}
        out = {"y_r": y["r"].clone(), "w_r": real["w_r"], "y_mu": y["mu"], "w_mu": real["w_mu"], "y_v": y["v"], "w_v": real["w_v"], "info": real["info"]}
        if seed is not None:
            rng = np.random.default_rng(seed)
            for k, wk in (("y_r", "w_r"), ("y_mu", "w_mu"), ("y_v", "w_v")):
                sd = torch.where(out[wk] > 0, 1.0 / torch.sqrt(torch.clamp(out[wk], min=1e-300)), torch.zeros_like(out[wk]))
                out[k] = out[k] + T64(rng.standard_normal(sd.numel())) * sd
        return out


# -------------------------------------------------------------------------------------------- summaries
def summ(x, H, P, xt=None):
    A = S2.functionals()
    Cp = A @ torch.linalg.solve(H, A.T)
    C0 = A @ torch.linalg.solve(P, A.T)
    sd, sd0 = torch.sqrt(torch.diagonal(Cp)), torch.sqrt(torch.diagonal(C0))
    est = A @ x
    n = lambda t: [float(v) for v in t.cpu().numpy()]
    out = {"est": n(est), "sd": n(sd), "prior_sd": n(sd0), "rho": n(sd / sd0), "corr_scale_L": [float(Cp[i, 24 + i] / (sd[i] * sd[24 + i])) for i in range(8)],
           "corr_scale_K": [float(Cp[i, 16 + i] / (sd[i] * sd[16 + i])) for i in range(8)]}
    if xt is not None:
        tru = A @ xt
        out.update({"truth": n(tru), "pull": n((est - tru) / sd)})
        cen = lambda a: a - a.mean(axis=1, keepdims=True)
        O, Ot = x[NG:2 * NG].reshape(NEg, NPg).cpu().numpy(), xt[NG:2 * NG].reshape(NEg, NPg).cpu().numpy()
        out["O_fine_corr_with_map"] = float(np.corrcoef(cen(O).reshape(-1), cen(Ot).reshape(-1))[0, 1])
    return out


def show(s, pre="   "):
    for lab, a, sc in (("scale", 0, 1e3), ("K", 16, 1.0), ("L (MeV)", 24, 1e3)):
        t = (" | truth " + " ".join("%+.3f" % (sc * v) for v in s["truth"][a:a + 8])) if "truth" in s else ""
        print("%s%-8s est %s | sd %s%s" % (pre, lab, " ".join("%+.3f" % (sc * v) for v in s["est"][a:a + 8]), " ".join("%.3f" % (sc * v) for v in s["sd"][a:a + 8]), t), flush=True)


def run(blocks, data, tag, log, xt=None, iters=30, verbose=False):
    t0 = time.time()
    zero = [B.chi2(B.stats(None), d) for B, d in zip(blocks, data)]
    x, parts_solver, pr, H, P, n = S2.solve(blocks, data, ELL, iters=iters, log=(log if verbose else None))
    parts = [B.chi2(B.stats(x), d) for B, d in zip(blocks, data)]              # recomputed at the returned point
    s = summ(x, H, P, xt)
    s.update({"chi2_zero_fields": zero, "chi2": parts, "chi2_as_the_solver_left_it": parts_solver, "prior_term": pr, "iterations": n, "iteration_cap": iters,
              "reached_the_stop_line": bool(n < iters), "info": [d["info"] for d in data],
              "rows": [{"phi_rows": B.nrow, "groups": B.G, "phi_dof": B.nrow - B.G, "group_rows_used": d["info"]["groups_used"]} for B, d in zip(blocks, data)]})
    log("%s: %d iterations ; chi2 [phi rows, group means, group variances] Z %s -> %s ; J/psi %s -> %s ; prior %.1f ; group rows used %d + %d   (%.0f s)"
        % (tag, n, " ".join("%.0f" % v for v in zero[0]), " ".join("%.1f" % v for v in parts[0]), " ".join("%.0f" % v for v in zero[1]),
           " ".join("%.1f" % v for v in parts[1]), pr, data[0]["info"]["groups_used"], data[1]["info"]["groups_used"], time.time() - t0))
    show(s)
    del H, P
    torch.cuda.empty_cache()
    return x, s


# -------------------------------------------------------------------------------------------- stages
def stage_windows():
    t0 = time.time()
    out, rep = {}, {"label": "probe, sandbox", "n_sigma": NSIG, "edge_over_half_width": EDGE}
    for res in ("Z", "J"):
        B = BlockD(res, with_data=False)
        ch = B.ch
        ms, ws, gs = [], [], []
        with torch.no_grad():
            for sl in B.chunks():
                m = ch.mass(None, sl)
                ok = (B.gid[sl] >= 0) & (m >= B.lo) & (m < B.hi)
                ms.append(m[ok].cpu().numpy())
                ws.append(ch.w[sl][ok].cpu().numpy())
                gs.append(B.gid[sl][ok].cpu().numpy())
        m, w, g = np.concatenate(ms), np.concatenate(ws), np.concatenate(gs)
        o = np.lexsort((m, g))
        m, w, g = m[o], w[o], g[o]
        cw = np.cumsum(w)
        start = np.searchsorted(g, np.arange(B.G), side="left")
        end = np.searchsorted(g, np.arange(B.G), side="right")
        base = np.where(start > 0, cw[np.maximum(start - 1, 0)], 0.0)
        tot = cw[end - 1] - base
        frac = (cw - base[g]) / tot[g]
        q = lambda p: m[np.minimum(np.searchsorted(g + np.minimum(frac, 1.0 - 1e-12), np.arange(B.G) + p), m.size - 1)]
        s68 = 0.5 * (q(0.84135) - q(0.15865))
        half = 0.5 * (B.hi - B.lo)
        hw = np.minimum(np.round(np.outer(NSIG, s68), ROUND[res]), half)
        full = np.full((3, NKEY), np.nan)
        full[:, B.gkey] = hw
        s_full = np.full(NKEY, np.nan)
        s_full[B.gkey] = s68
        out["hw_" + res], out["s68_" + res] = full, s_full
        rep[res] = {"groups": B.G, "rows": B.nrow, "sigma68_min_median_max": [float(s68.min()), float(np.median(s68)), float(s68.max())],
                    "half_widths_median": [float(np.median(h)) for h in hw], "capped_at_frozen": [int((h >= half).sum()) for h in hw],
                    "pairs_in_groups_frozen_window": int(m.size)}
        print("%s: %d rows, %d groups ; sigma68 min %.4g median %.4g max %.4g GeV ; median half widths (1.5, 2, 2.5) %s ; capped at the frozen window %s   (%.0f s)"
              % (res, B.nrow, B.G, s68.min(), np.median(s68), s68.max(), " ".join("%.4g" % np.median(h) for h in hw), rep[res]["capped_at_frozen"], time.time() - t0), flush=True)
        del B
        torch.cuda.empty_cache()
    np.savez(os.path.join(HERE, "nd_windows%s.npz" % TAG), **out)
    json.dump(rep, open(os.path.join(HERE, "nd_windows%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def stage_ka():
    t0 = time.time()
    ref = json.load(open(os.path.join(PROBES, "2026-12-03_network_joint", "nj_data_run.json"), encoding="utf-8"))["all_data"]
    exp0 = {"Z": ref["Z_rows_chi2"]["no_fields"], "J": ref["J_rows_chi2"]["no_fields"]}
    out = {"label": "probe, sandbox", "KD0": {}, "KD3": {}}
    for res in ("Z", "J"):
        B2 = S2.Block2(res)
        BD = BlockD(res, chain=B2.ch)
        d = BD.data(0, dilute=False)
        st = BD.stats("layer")
        c0 = float(torch.sum(BD.white(d["y_r"] - st["mean"], d["w_r"]) ** 2))
        out["KD0"][res] = {"chi2": c0, "expected": exp0[res], "pass": bool(abs(c0 - exp0[res]) < 0.5) or SMOKE, "rows": BD.nrow, "groups": BD.G}
        print("KD0 %s: phi rows on data with the layer at B, no dilution: chi2 %.3f (version 1: %.3f) -> %s   (%.0f s)"
              % (res, c0, exp0[res], abs(c0 - exp0[res]) < 0.5, time.time() - t0), flush=True)
        BD.set_window(0, t_on=False)
        BD.dil_r = torch.ones(BD.nrow, dtype=F64, device=DEV)
        x = 0.5 * S2.truth_vector(B2.ch)
        s2, Jr2, Jm2, Jv2 = B2.stats_and_jac(x)
        sd, Jr, Jm, Jv = BD.stats_and_jac(x)
        rel = lambda a, b: float(torch.max(torch.abs(a - b)) / torch.max(torch.abs(b)))
        w = {"mean": rel(sd["mean"], s2["mean"]), "mu": rel(sd["mu"], s2["mu"]), "v": rel(sd["v"], s2["v"]),
             "Jr": rel(Jr, Jr2), "Jm": rel(Jm, Jm2), "Jv": rel(Jv, Jv2)}
        ok = all(w[k] < 1e-10 for k in ("mean", "mu", "v")) and all(w[k] < 1e-8 for k in ("Jr", "Jm", "Jv"))
        out["KD3"][res] = {"largest_relative_difference": w, "pass": bool(ok)}
        print("KD3 %s: against ns_step2.Block2 (frozen window, no subtraction): %s -> %s   (%.0f s)"
              % (res, " ".join("%s %.1e" % kv for kv in w.items()), ok, time.time() - t0), flush=True)
        del B2, BD, Jr, Jm, Jv, Jr2, Jm2, Jv2
        torch.cuda.empty_cache()
    json.dump(out, open(os.path.join(HERE, "nd_ka%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def stage_world():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    blocks = [BlockD("Z"), BlockD("J")]
    xt = S2.truth_vector(blocks[0].ch)
    out = {"label": "probe, sandbox; closed worlds with background", "ell": ELL, "tail": TAIL, "runs": {}}
    R = out["runs"]

    def world(tag, wi, scn, seed=None, kss_true=None, tail=False):
        data = [blocks[0].pseudo(wi, scn, None if seed is None else seed, kss_true),
                blocks[1].pseudo(wi, scn, None if seed is None else seed + 17, None, 20261499 if tail else None)]
        _, s = run(blocks, data, tag, log, xt)
        R[tag] = s
        return s

    world("n2.0_none", 2, "none")
    world("n2.0_line", 2, "line")
    world("n2.0_exp", 2, "exp")
    world("n2.0_kss1.3", 2, "line", kss_true=1.3)
    for wi in (0, 1, 3):
        world("%s_line" % WNAME[wi], wi, "line")
    for wi in (0, 1, 2, 3):
        world("%s_tail" % WNAME[wi], wi, "line", tail=True)
    for k in range(1 if SMOKE else 3):
        world("n2.0_line_seed_%d" % (20261401 + k), 2, "line", seed=20261401 + k)
    a = lambda tag, i: np.array(R[tag]["est"][i:i + 8])
    sd = lambda tag, i: np.array(R[tag]["sd"][i:i + 8])
    d = lambda t1, t0_, i: a(t1, i) - a(t0_, i)
    T = out["tests"] = {}
    kd4 = max(float(np.max(np.abs(d("n2.0_line", "n2.0_none", i)) / sd("n2.0_line", i))) for i in (0, 16, 24))
    T["KD4"] = {"largest_difference_in_posterior_errors": kd4, "pass": bool(kd4 < 0.2)}
    T["PW1"] = {"K_shift_max": float(np.max(np.abs(d("n2.0_exp", "n2.0_line", 16)))), "L_shift_max_MeV": float(1e3 * np.max(np.abs(d("n2.0_exp", "n2.0_line", 24))))}
    T["PW1"]["hit"] = bool(T["PW1"]["K_shift_max"] < 0.005 and T["PW1"]["L_shift_max_MeV"] < 0.3)
    T["PW2"] = {"K_shift_max": float(np.max(np.abs(d("n2.0_kss1.3", "n2.0_line", 16)))), "scale_shift_max": float(np.max(np.abs(d("n2.0_kss1.3", "n2.0_line", 0))))}
    T["PW2"]["hit"] = bool(T["PW2"]["K_shift_max"] < 0.01 and T["PW2"]["scale_shift_max"] < 3e-5)
    tb = {w: {"K_mean_bias": float(np.mean(d("%s_tail" % w, "%s_line" % w, 16))), "L_mean_abs_bias_MeV": float(1e3 * np.mean(np.abs(d("%s_tail" % w, "%s_line" % w, 24)))),
              "scale_mean_bias": float(np.mean(d("%s_tail" % w, "%s_line" % w, 0))),
              "K_bias": [float(v) for v in d("%s_tail" % w, "%s_line" % w, 16)], "L_bias_MeV": [float(1e3 * v) for v in d("%s_tail" % w, "%s_line" % w, 24)],
              "scale_bias": [float(v) for v in d("%s_tail" % w, "%s_line" % w, 0)]} for w in WNAME}
    out["tail_bias"] = tb
    T["PW3"] = {"hit": bool(abs(tb["frozen"]["K_mean_bias"]) >= 2.0 * abs(tb["n2.0"]["K_mean_bias"]))}
    T["PW4"] = {"hit": bool(tb["frozen"]["L_mean_abs_bias_MeV"] > 2.0 and tb["n2.0"]["L_mean_abs_bias_MeV"] < 0.5 * tb["frozen"]["L_mean_abs_bias_MeV"])}
    noisy = [R[k] for k in R if "_seed_" in k]
    rms = lambda i: float(np.sqrt(np.mean(np.square([v for r in noisy for v in r["pull"][i:i + 8]]))))
    out["pull_rms"] = {"scale": rms(0), "K": rms(16), "L": rms(24), "d": rms(8)}
    T["PW5"] = {"hit": bool(all(0.5 <= out["pull_rms"][k] <= 1.3 for k in ("scale", "K", "L")))}
    log("tail bias per window (K mean, |L| mean in MeV, scale mean): " + " ; ".join("%s %+.4f %.2f %+.2e" % (w, tb[w]["K_mean_bias"], tb[w]["L_mean_abs_bias_MeV"], tb[w]["scale_mean_bias"]) for w in WNAME))
    log("pull rms %s ; tests %s   (%.0f s)" % ({k: round(v, 2) for k, v in out["pull_rms"].items()}, json.dumps(T), time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "nd_world%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def stage_data():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    blocks = [BlockD("Z"), BlockD("J")]
    out = {"label": "probe, sandbox; data readings are not results", "ell": ELL, "kss_Z": KSS_Z, "band_J": BAND_J, "runs": {}}
    fields = {}
    plan = [("n2.0", 2, {}, {}), ("n1.5", 1, {}, {}), ("n2.5", 3, {}, {}), ("frozen", 0, {}, {}),
            ("n2.0_kss1.0", 2, {"kss": 1.0}, {}), ("n2.0_kss2.0", 2, {"kss": 2.0}, {}), ("n2.0_b0.9", 2, {}, {"bscale": 0.9}), ("n2.0_b1.1", 2, {}, {"bscale": 1.1})]
    if SMOKE:
        plan = plan[:2]
    for tag, wi, oz, oj in plan:
        data = [blocks[0].data(wi, **oz), blocks[1].data(wi, **oj)]
        x, s = run(blocks, data, tag, log, iters=int(os.environ.get("ND_ITERS", "60")), verbose=True)
        out["runs"][tag] = s
        fields[tag] = x.cpu().numpy()
        json.dump(out, open(os.path.join(HERE, "nd_data_run%s.json" % TAG), "w", encoding="utf-8"), indent=1)
    np.savez(os.path.join(HERE, "nd_step2_fields%s.npz" % TAG), **{k.replace(".", "p"): v for k, v in fields.items()})
    # ---- the predictions
    R, T = out["runs"], {}
    if not SMOKE:
        a = lambda tag, i: np.array(R[tag]["est"][i:i + 8])
        sd = lambda tag, i: np.array(R[tag]["sd"][i:i + 8])
        inner, outer = [2, 3, 4, 5], [0, 1, 6, 7]
        Kin = float(a("n2.0", 16)[inner].mean())
        T["PD1"] = {"K_inner_mean": Kin, "hit": bool(0.08 <= Kin <= 0.13)}
        T["PD2"] = {"bins_higher_in_frozen": int(np.sum(a("frozen", 16) > a("n2.0", 16))), "hit": bool(np.sum(a("frozen", 16) > a("n2.0", 16)) >= 6)}
        sc_in, sc_out = float(a("n2.0", 0)[inner].mean()), float(a("n2.0", 0)[outer].mean())
        T["PD3"] = {"scale_inner": sc_in, "scale_outer": sc_out, "hit": bool(abs(sc_in - 9.08e-4) < 1.5e-4 and abs(sc_out - 1.242e-3) < 2.5e-4)}
        nz = int(np.sum(np.abs(a("n2.0", 24)) < 2.0 * sd("n2.0", 24)))
        T["PD4"] = {"bins_within_2_errors_of_zero": nz, "hit": bool(nz >= 6)}
        per = []
        for i in range(2):
            used = R["n2.0"]["rows"][i]["group_rows_used"]
            per.append((R["n2.0"]["chi2"][i][1] + R["n2.0"]["chi2"][i][2]) / (2.0 * used))
        T["PD5"] = {"chi2_per_group_row": per, "hit": bool(0.8 <= per[0] <= 1.5 and per[1] > 1.5)}
        dk = np.abs(a("n2.5", 16) - a("n1.5", 16)) / np.maximum(sd("n2.0", 16), 1e-300)
        T["PD6"] = {"difference_in_posterior_errors": [float(v) for v in dk], "hit": bool(np.sum(dk[inner] > 3.0) >= 2)}
        v1 = np.load(os.path.join(PROBES, "2026-12-03_network_joint", "fields_centred", "joint_finegrid.npz"))["O"]
        O = fields["n2.0"][NG:2 * NG].reshape(NEg, NPg)
        cen = lambda z: z - z.mean(axis=1, keepdims=True)
        cc = float(np.corrcoef(cen(O).reshape(-1), cen(v1).reshape(-1))[0, 1])
        T["PD7"] = {"correlation": cc, "hit": bool(cc > 0.95)}
        out["tests"] = T
        log("predictions: " + json.dumps(T))
    json.dump(out, open(os.path.join(HERE, "nd_data_run%s.json" % TAG), "w", encoding="utf-8"), indent=1)
    log("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    {"windows": stage_windows, "ka": stage_ka, "world": stage_world, "data": stage_data}[STAGE]()
