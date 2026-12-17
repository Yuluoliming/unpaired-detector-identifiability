# -*- coding: utf-8 -*-
"""FGDATA1-REV1: the Z charge rows of 8.8 as a block of the field solve (my implementation from the frozen text).

Model side, per pair of the Z chain (the chain's response formula of 8.3, the chain's own mass with the direction term):
    1/pT = (1 + rp) / gpt,  rp = c + (1 + K)(r - c) + E + q (ptd / 45) O - L / ptd   for the corrected muons (else rp = r)
    q    = 1/pT(+) - 1/pT(-)
    s    = sig((m - 81) / 0.25) sig((101 - m) / 0.25),   m the chain's mass at the same fields
    a    = sig((min(pT+, pT-) - P) / tau_P),   b = sig((pT(mumu) - T) / tau_T),
           pT(mumu)^2 = pT+^2 + pT-^2 + 2 pT+ pT- cos(D), D the opening angle in phi the chain's mass uses
    class weights (a(1-b), a b, (1-a)(1-b), (1-a) b);  row = 4 (8 eta-bin(+) + eta-bin(-)) + class, the eta bins
    those of the chain's rows (iep, ien)
    R_row = sum w s c q / sum w s c   (w the model weight, Z pass map included)
Row error (8.8, DESIGN 2026-12-09): data part (Q2/S1)/(S1^2/S2) from the data's sums, plus the model's own sampling
variance of the row at the bare kernel (x = None); rows enter when the data's S1 and the model's effective number
(sum ws)^2 / sum (ws)^2 at x = None are both >= 400.  No free offset, no background subtraction.
Derivative: dR = sum w [d(s c q) - R d(s c)] / S0, autograd through the chain, one scalar per class.
The block has the interface the mass blocks have in rev_solver.py: stats, stats_and_jac, white, chi2.
"""
import numpy as np
import torch

import rev_env as E

S2, ND, DEV, F64, NU, T64 = E.S2, E.ND, E.DEV, E.F64, E.NU, E.T64
CHUNK = S2.CHUNK
SIG = torch.sigmoid
NROW = 256


class ChargeRows:
    res = "Zq"

    def __init__(self, chain, data_npz, cfg="main"):
        z = np.load(data_npz)
        i = [str(s) for s in z["names"]].index(cfg)
        self.cfg = cfg
        self.P, self.tP, self.T, self.tT = E.CHARGE_CFG[cfg]
        self.lo, self.hi, self.tau = E.CHARGE_WINDOW
        self.ch = chain
        self.S1d, self.S2d, self.Q2d, self.SQd = (np.asarray(z[k][i], dtype=np.float64) for k in ("S1", "S2", "Q2", "SQ"))
        self.grp = chain.iep * 8 + chain.ien
        with np.errstate(divide="ignore", invalid="ignore"):
            self.var_d_all = (self.Q2d / self.S1d) / (self.S1d ** 2 / self.S2d)
            self.y_all = self.SQd / self.S1d
        S = self.sums(None)
        s0 = torch.clamp(S[0], min=1e-300)
        R = S[1] / s0
        self.var_m_all = ((S[4] - 2.0 * R * S[3] + R * R * S[2]) / s0 ** 2).cpu().numpy()
        self.neff_m_all = (S[0] ** 2 / torch.clamp(S[2], min=1e-300)).cpu().numpy()
        ok = (self.S1d >= E.MIN_N) & (self.neff_m_all >= E.MIN_N) & np.isfinite(self.var_d_all) & (self.var_d_all > 0) & np.isfinite(self.var_m_all)
        self.used = np.flatnonzero(ok)
        self.nrow = int(self.used.size)
        self.rows_per_class = [int((self.used % 4 == c).sum()) for c in range(4)]
        self.tb = torch.as_tensor(self.used, device=DEV)
        lut = torch.full((NROW,), -1, dtype=torch.int64, device=DEV)
        lut[self.tb] = torch.arange(self.nrow, device=DEV)
        self.rid_of_row = lut
        self.w_r_np = 1.0 / (self.var_d_all[ok] + self.var_m_all[ok])
        self.y_r_np = self.y_all[ok]
        self.empty = torch.zeros(0, dtype=F64, device=DEV)

    def data(self):
        return {"y_r": T64(self.y_r_np), "w_r": T64(self.w_r_np), "y_mu": self.empty, "w_mu": self.empty, "y_v": self.empty, "w_v": self.empty}

    def chunks(self):
        return [slice(a, min(a + CHUNK, self.ch.n)) for a in range(0, self.ch.n, CHUNK)]

    def terms(self, vals, sl):
        """-> w, s, [four class weights], q of a slice (differentiable in the leaves of vals)."""
        ch = self.ch
        g = lambda a: a[sl]
        pt = []
        for k, s in enumerate("pn"):
            r = g(getattr(ch, "r_" + s))
            if vals is None:
                rp = r
            else:
                Ef, Of, Kf, Lf = vals[4 * k:4 * k + 4]
                c = g(getattr(ch, "c_" + s))
                rp = torch.where(g(getattr(ch, "corr_" + s)), c + (1.0 + Kf) * (r - c) + Ef + g(getattr(ch, "fo_" + s)) * Of - Lf * g(getattr(ch, "ipt_" + s)), r)
            pt.append(g(getattr(ch, "gpt_" + s)) / (1.0 + rp))
        m = ch.mass(vals, sl)
        cd = ch.cos_d(vals, sl) if (ch.mode != "off" and ch.rotate_mass) else g(ch.cdphi)
        s_ = SIG((m - self.lo) / self.tau) * SIG((self.hi - m) / self.tau)
        q = 1.0 / pt[0] - 1.0 / pt[1]
        a = SIG((torch.minimum(pt[0], pt[1]) - self.P) / self.tP)
        pll = torch.sqrt(torch.clamp(pt[0] * pt[0] + pt[1] * pt[1] + 2.0 * pt[0] * pt[1] * cd, min=1e-12))
        b = SIG((pll - self.T) / self.tT)
        return g(ch.w), s_, (a * (1.0 - b), a * b, (1.0 - a) * (1.0 - b), (1.0 - a) * b), q

    def vals(self, x, sl):
        return None if x is None else self.ch.gather(x, sl)

    def sums(self, x):
        """Per row (256): sum ws, ws q, (ws)^2, (ws)^2 q, (ws)^2 q^2 with ws = w s c."""
        S = torch.zeros((5, NROW), dtype=F64, device=DEV)
        with torch.no_grad():
            for sl in self.chunks():
                w, s_, cs, q = self.terms(self.vals(x, sl), sl)
                g4 = 4 * self.grp[sl]
                for c, wc in enumerate(cs):
                    ws = w * s_ * wc
                    for k, v in enumerate((ws, ws * q, ws * ws, ws * ws * q, ws * ws * q * q)):
                        S[k].index_add_(0, g4 + c, v)
        return S

    def stats(self, x):
        S = self.sums(x)
        s0 = torch.clamp(S[0], min=1e-300)
        R = S[1] / s0
        return {"R_all": R, "S0_all": s0, "mean": R[self.tb], "mu": self.empty, "v": self.empty}

    def stats_and_jac(self, x):
        ch = self.ch
        st = self.stats(x)
        R, S0 = st["R_all"], st["S0_all"]
        J = torch.zeros((self.nrow, NU), dtype=F64, device=DEV)
        for sl in self.chunks():
            idx = ch.index(sl)
            leaves = [x[i].detach().clone().requires_grad_(True) for i in idx]
            w, s_, cs, q = self.terms(leaves, sl)
            g4 = 4 * self.grp[sl]
            for c, wc in enumerate(cs):
                row = g4 + c
                rid = self.rid_of_row[row]
                use = rid >= 0
                scal = torch.sum(use.to(F64) * w * s_ * wc * (q - R[row]) / S0[row])
                gr = torch.autograd.grad(scal, leaves, retain_graph=(c < 3))
                for k in range(8):
                    J.index_put_((rid[use], idx[k][use]), gr[k][use], accumulate=True)
                del gr, scal
            del leaves, w, s_, cs, q
        return st, J, torch.zeros((0, NU), dtype=F64, device=DEV), torch.zeros((0, NU), dtype=F64, device=DEV)

    def white(self, V, w):
        return V * torch.sqrt(w)[:, None] if V.dim() == 2 else V * torch.sqrt(w)

    def chi2(self, st, d):
        return [float(torch.sum(d["w_r"] * (d["y_r"] - st["mean"]) ** 2)), 0.0, 0.0]

    def contributions(self, st, d):
        """Per used row: (row index, group, class, eta bins, data value, model value, error, chi2 contribution)."""
        y, m, w = d["y_r"].cpu().numpy(), st["mean"].cpu().numpy(), d["w_r"].cpu().numpy()
        out = []
        for k, r in enumerate(self.used):
            gi, c = divmod(int(r), 4)
            out.append({"row": int(r), "group": gi, "eta_bin_plus": gi // 8, "eta_bin_minus": gi % 8, "class": c, "data": float(y[k]), "model": float(m[k]),
                        "error": float(1.0 / np.sqrt(w[k])), "pull": float((y[k] - m[k]) * np.sqrt(w[k])), "chi2": float(w[k] * (y[k] - m[k]) ** 2)})
        return out
