# -*- coding: utf-8 -*-
"""The differentiable chain of the network route, Z pairs:  fields -> residual -> pT -> mass -> rows  (probe).

Everything a correction of the kind  E(eta, phi) + q (pT / 45) O(eta, phi)  does to a row's statistic is computed
here in torch, so the loss can be differentiated with respect to the network's weights.  No derivative table, no
linear response.  Inputs: the per-pair arrays of nc_extract.py (kernel draws WITHOUT the simulated map, theta = B).

    residual   r' = c + (1 + kappa_g)(r - c) + q (pT/45) d_g + a_g - eps_g / pT        (the layer at B, fixed)
                    + E + q (pT/45) O                                                   (the fields)
    pT' = generator pT / (1 + r'),   mass from pT', the reconstructed eta and the reconstructed opening angle
    window     s(m) = sigmoid((m - 81)/tau) sigmoid((101 - m)/tau),  tau = 0.25 GeV
    row        (eta+, phi+, eta-, phi-) bin of the pair (fixed);  statistic = sum(w s m) / sum(w s)
The formulas are g3fit3_gpu.chunk_entries' (lines 164-199), with the fields added.
"""
import numpy as np
import torch

M_MU = 0.1056583745
M0, LO, HI, TAU = 91.1876, 81.0, 101.0, 0.25
NE, NP = 8, 12
NBIN = NE * NP * NE * NP


class Chain:
    def __init__(self, path, pair_stride=2, dev="cuda", pair_offset=0):
        z = np.load(path)
        sl = slice(pair_offset, None, pair_stride)
        self.dev = torch.device(dev)
        f64 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=self.dev)
        self.n = int(z["w"][sl].size)
        self.pool_stride = int(z["stride"]) * pair_stride
        pad = lambda k: f64(np.concatenate([z["par_" + k], [0.0]]))
        kap, a_, d_, eps = pad("kappa"), pad("a"), pad("d"), pad("eps")
        self.cmap = f64(z["cmap"])
        for s, q in (("p", 1.0), ("n", -1.0)):
            g = torch.as_tensor(z["grp_" + s][sl].astype(np.int64), device=self.dev)
            r, c, gpt, ptd, er = (f64(z[k + "_" + s][sl]) for k in ("r", "c", "gpt", "ptd", "er"))
            eg, pg = f64(z["eg_" + s][sl]), f64(z["pg_" + s][sl])
            corr = g < 4
            x = q * ptd / 45.0
            rp0 = torch.where(corr, c + (1.0 + kap[g]) * (r - c) + x * d_[g] + a_[g] - eps[g] / ptd, r)
            row = torch.clamp(((eg + 2.4) * (48 / 4.8)).to(torch.int64), 0, 47)
            col = torch.clamp(((pg + np.pi) * (96 / (2.0 * np.pi))).to(torch.int64), 0, 95)
            truth = torch.where(eg.abs() < 2.4, self.cmap[row, col], torch.zeros_like(eg))
            setattr(self, "rp0_" + s, rp0)
            setattr(self, "fe_" + s, corr.to(torch.float64))                       # factor of E
            setattr(self, "fo_" + s, torch.where(corr, x, torch.zeros_like(x)))   # factor of O (charge and pT inside)
            setattr(self, "gpt_" + s, gpt)
            setattr(self, "ch_" + s, torch.cosh(er))
            setattr(self, "sh_" + s, torch.sinh(er))
            setattr(self, "eta_" + s, eg.to(torch.float32))
            setattr(self, "phi_" + s, pg.to(torch.float32))
            setattr(self, "truth_" + s, truth)
        self.cdphi, self.w = f64(z["cdphi"][sl]), f64(z["w"][sl])
        self.bin = torch.as_tensor(z["row"][sl].astype(np.int64), device=self.dev)
        self.m_off, self.m_on = f64(z["m_off"][sl]), f64(z["m_on"][sl])
        self.zcell = torch.as_tensor(z["zcell"][sl], device=self.dev)

    def mass(self, Ep=None, Op=None, En=None, On=None, sl=None):
        """Mass of every pair (or of the pairs in the slice sl; the field values then belong to that slice)."""
        g = (lambda a: a) if sl is None else (lambda a: a[sl])
        rp, rn = g(self.rp0_p), g(self.rp0_n)
        if Ep is not None:
            rp = rp + g(self.fe_p) * Ep
            rn = rn + g(self.fe_n) * En
        if Op is not None:
            rp = rp + g(self.fo_p) * Op
            rn = rn + g(self.fo_n) * On
        p1, p2 = g(self.gpt_p) / (1.0 + rp), g(self.gpt_n) / (1.0 + rn)
        mm = M_MU * M_MU
        e1 = torch.sqrt(p1 * p1 * g(self.ch_p) ** 2 + mm)
        e2 = torch.sqrt(p2 * p2 * g(self.ch_n) ** 2 + mm)
        return torch.sqrt(torch.clamp(2.0 * mm + 2.0 * (e1 * e2 - p1 * p2 * (g(self.cdphi) + g(self.sh_p) * g(self.sh_n))), min=0.0))

    def mass_truth(self):
        """World M's pseudo-data: the simulated map as the charge-odd field."""
        return self.mass(None, self.truth_p, None, self.truth_n)

    @staticmethod
    def soft(m, tau=TAU):
        return torch.sigmoid((m - LO) / tau) * torch.sigmoid((HI - m) / tau)

    def sums(self, m, tau=TAU):
        """Per (eta+, phi+, eta-, phi-) bin: sum ws, sum ws x, and the variance of the weighted mean."""
        ws = self.w * self.soft(m, tau)
        x = m - M0
        z = lambda v: torch.zeros(NBIN, dtype=torch.float64, device=self.dev).index_add_(0, self.bin, v)
        s0, s1 = z(ws), z(ws * x)
        mean = s1 / torch.clamp(s0, min=1e-30)
        var = z(ws * ws * (x - mean[self.bin]) ** 2) / torch.clamp(s0, min=1e-30) ** 2
        return s0, mean, var, z(ws * ws)


def data_rows(sums):
    """sums (..., 6) of nc_data.py -> (sum s, mean x, variance of the mean)."""
    s0, s1, s2, t0, t1, t2 = (sums[..., k] for k in range(6))
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = s1 / s0
        var = (t2 - 2.0 * mean * t1 + mean * mean * t0) / (s0 * s0)
    return s0, mean, var


def groups_of(bins):
    """Offset group of a row: (eta+, eta-, phi- minus phi+)."""
    iep, jp, ien, jn = np.unravel_index(bins, (NE, NP, NE, NP))
    _, g = np.unique((iep * NE + ien) * NP + (jn - jp) % NP, return_inverse=True)
    return g, int(g.max()) + 1
