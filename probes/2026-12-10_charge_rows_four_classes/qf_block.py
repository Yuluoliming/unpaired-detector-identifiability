# -*- coding: utf-8 -*-
"""The charge rows in four classes as a block of the field solve (probe; closed worlds only).

Label: probe; my check, no second implementation.  Numbers not to be quoted.  Design: DESIGN.md of this folder.
The two-class block of 2026-12-09 (qc_block.ChargeBlock) is imported unchanged; ChargeBlock4 below replaces what
depends on the number of classes (the data sums it reads, terms, sums, the Jacobian) and inherits the rest (muons,
stats, white, chi2, pseudo, zeroed).

A model pair, after the kernel and the fields (as ChainT.mass):
    q     = 1/pT(+) - 1/pT(-)
    s     = soft window (81, 101, tau 0.25 GeV) of the chain's mass
    ps    = min(pT(+), pT(-));   pTll = sqrt(pT(+)^2 + pT(-)^2 + 2 pT(+) pT(-) cos D)
            cos D = the cosine of the stored opening angle that the chain's own mass uses (ChainT.cos_d: the kernel's
            direction residual times its shrink factor plus the rotation of the direction term at the fields; in mode
            'off' the kernel's own cdphi)
    a = sig((ps - P) / tau_P),  b = sig((pTll - T) / tau_T)
    class 0 = a (1 - b)   softer muon above P, pair pT below T
          1 = a b         softer muon above P, pair pT above T
          2 = (1 - a)(1 - b)
          3 = (1 - a) b
    row = 4 x group + class,   R = sum(w s c q) / sum(w s c)
Row error, entry rule (data count and model effective number at least 400), no free offset: as the two-class block.

The fake efficiency of the pseudo-data (closed worlds only): `shape` names the factor and which muon carries it
('slope', 'endcap', 'step35', 'step40', 'step45'; prefix 'neg_' = on the negative muon); it multiplies the pair's
weight in the truth statistics only, with the pT of that muon after the response at the world's truth.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
QC = os.path.join(PROBES, "2026-12-09_charge_rows_in_the_chain")
sys.path.insert(0, QC)
import torch  # noqa: E402
import qc_block as QB  # noqa: E402  (QC_CPU=1 maps the chain to the CPU; '--smoke' in argv -> small pools)

VW, M, ND, S2 = QB.VW, QB.M, QB.ND, QB.S2
F64, DEV, T64, NU = QB.F64, QB.DEV, QB.T64, QB.NU
SIG = torch.sigmoid
NCLS = 4
NROW = 64 * NCLS
CLASS_NAMES = ("soft hi, pair lo", "soft hi, pair hi", "soft lo, pair lo", "soft lo, pair hi")
ETA_ENDCAP = 1.2


def split_shape(name):
    """'neg_step40' -> ('step40', 1): the factor's form and which muon carries it (0 positive, 1 negative)."""
    return (name[4:], 1) if name.startswith("neg_") else (name, 0)


def factor(form, amp, pt, abs_eta):
    """The efficiency of one muon relative to the model's, per pair (pt, abs_eta of that muon)."""
    if form == "slope":
        return 1.0 + amp * 20.0 / pt
    if form == "endcap":
        return 1.0 + amp * (20.0 / pt) * (abs_eta >= ETA_ENDCAP).to(pt.dtype)
    if form.startswith("step"):
        return 1.0 + amp * (pt < float(form[4:])).to(pt.dtype)
    raise ValueError("unknown shape %r" % form)


class ChargeBlock4(QB.ChargeBlock):
    res = "Zq4"

    def __init__(self, chain, data_npz, cfg="main", lo=81.0, hi=101.0, tau=0.25, min_n=400.0):
        z = np.load(data_npz)
        names = [str(s) for s in z["names"]]
        i = names.index(cfg)
        self.cfg = cfg
        self.pcut, self.tau_p, self.tcut, self.tau_t = (float(z[k][i]) for k in ("P", "tauP", "T", "tauT"))
        self.ch, self.lo, self.hi, self.tau = chain, lo, hi, tau
        self.S1d, self.S2d, self.Q2d = (np.asarray(z[k][i], dtype=np.float64).reshape(-1) for k in ("S1", "S2", "Q2"))
        assert self.S1d.size == NROW
        self.g64 = chain.iep * 8 + chain.ien                    # group of every pair (the rows' eta bins; as the cached rows)
        self.hold, self.eff_amp, self.truth_x, self.shape = False, 0.0, None, "slope"
        with np.errstate(invalid="ignore", divide="ignore"):
            neff_d = self.S1d ** 2 / self.S2d
            self.var_d_all = (self.Q2d / self.S1d) / neff_d
        st = self.stats(None)
        neff_m = (st["S0_all"] ** 2 / torch.clamp(st["S2_all"], min=1e-300)).cpu().numpy()
        self.var_m_all = st["var_m_all"].cpu().numpy()
        ok = (self.S1d >= min_n) & (neff_m >= min_n) & np.isfinite(self.var_d_all) & (self.var_d_all > 0) & np.isfinite(self.var_m_all)
        self.used = np.flatnonzero(ok)
        self.nrow = int(self.used.size)
        self.rows_per_class = [int((self.used % NCLS == c).sum()) for c in range(NCLS)]
        self.tb = torch.as_tensor(self.used, device=DEV)
        lut = torch.full((NROW,), -1, dtype=torch.int64, device=DEV)
        lut[self.tb] = torch.arange(self.nrow, device=DEV)
        self.rid_of_row = lut
        self.w_r = T64(1.0 / (self.var_d_all[ok] + self.var_m_all[ok]))
        self.empty = torch.zeros(0, dtype=F64, device=DEV)

    def pair_pt(self, vals, sl, pt):
        ch = self.ch
        cd = ch.cdphi[sl] if (ch.mode == "off" or not ch.rotate_mass) else ch.cos_d(vals, sl)
        return torch.sqrt(torch.clamp(pt[0] * pt[0] + pt[1] * pt[1] + 2.0 * pt[0] * pt[1] * cd, min=1e-6))

    def terms(self, vals, sl, hold=False, eff_amp=0.0):
        """-> w, s, [c0, c1, c2, c3], q of the pairs of a slice (differentiable in the leaves of vals)."""
        ch = self.ch
        pt, inv = self.muons(vals, sl)
        m = ch.mass(vals, sl)
        s = SIG((m - self.lo) / self.tau) * SIG((self.hi - m) / self.tau)
        q = inv[0] - inv[1]
        a = SIG((torch.minimum(pt[0], pt[1]) - self.pcut) / self.tau_p)
        b = SIG((self.pair_pt(vals, sl, pt) - self.tcut) / self.tau_t)
        if hold:
            s, a, b = s.detach(), a.detach(), b.detach()
        w = ch.w[sl]
        if eff_amp:                                              # a fake efficiency of the pseudo-data only
            form, k = split_shape(self.shape)
            w = w * factor(form, eff_amp, pt[k].detach(), torch.abs(torch.asinh((ch.sh_p, ch.sh_n)[k][sl])))
        return w, s, [a * (1.0 - b), a * b, (1.0 - a) * (1.0 - b), (1.0 - a) * b], q

    def sums(self, x, eff_amp=0.0):
        """Per row (256): sum ws, ws q, (ws)^2, (ws)^2 q, (ws)^2 q^2 with ws = w s c."""
        S = torch.zeros((5, NROW), dtype=F64, device=DEV)
        with torch.no_grad():
            for sl in self.chunks():
                w, s, cs, q = self.terms(self.vals(x, sl), sl, eff_amp=eff_amp)
                g4 = NCLS * self.g64[sl]
                for cls, c in enumerate(cs):
                    ws = w * s * c
                    for k, v in enumerate((ws, ws * q, ws * ws, ws * ws * q, ws * ws * q * q)):
                        S[k].index_add_(0, g4 + cls, v)
        return S

    def stats_and_jac(self, x):
        ch = self.ch
        st = self.stats(x)
        R_, S0 = st["R_all"], st["S0_all"]
        J = torch.zeros((self.nrow, NU), dtype=F64, device=DEV)
        for sl in self.chunks():
            idx = ch.index(sl)
            leaves = [x[i].detach().clone().requires_grad_(True) for i in idx]
            w, s, cs, q = self.terms(leaves, sl, hold=self.hold)
            g4 = NCLS * self.g64[sl]
            for cls, c in enumerate(cs):
                row = g4 + cls
                rid = self.rid_of_row[row]
                ok = rid >= 0
                scal = torch.sum(ok.to(F64) * w * s * c * (q - R_[row]) / S0[row])
                gr = torch.autograd.grad(scal, leaves, retain_graph=(cls < NCLS - 1))
                for k in range(8):
                    J.index_put_((rid[ok], idx[k][ok]), gr[k][ok], accumulate=True)
                del gr, scal
            del leaves, w, s, cs, q
        return st, J, torch.zeros((0, NU), dtype=F64, device=DEV), torch.zeros((0, NU), dtype=F64, device=DEV)


class BlockZShape(VW.BlockV):
    """The Z mass rows (BlockV) with an optional fake efficiency of one charge in the truth statistics only."""
    eff_amp, shape = 0.0, "slope"

    def stats(self, x):
        if isinstance(x, str) and x == "truth" and self.eff_amp:
            ch = self.ch
            saved = ch.w
            k = ch.gather(self.truth_x, slice(None)) if self.truth_x is not None else ch.truth(slice(None), with_map=True)
            form, j = split_shape(self.shape)
            f = lambda name: getattr(ch, name + "_" + "pn"[j])
            E, O, K, L = k[4 * j:4 * j + 4]
            pt = f("gpt") / (1.0 + torch.where(f("corr"), f("c") + (1.0 + K) * (f("r") - f("c")) + E + f("fo") * O - L * f("ipt"), f("r")))
            ch.w = saved * factor(form, self.eff_amp, pt, torch.abs(torch.asinh(f("sh"))))
            del k, pt, E, O, K, L
            try:
                return VW.BlockV.stats(self, x)
            finally:
                ch.w = saved
        return VW.BlockV.stats(self, x)


class ChargeBlock2(QB.ChargeBlock):
    """The two-class block of 2026-12-09 with the shapes of this folder (for the known answers KP5a, KP5b)."""
    shape = "slope"

    def terms(self, vals, sl, hold=False, eff_amp=0.0):
        w, s, chi, clo, q = QB.ChargeBlock.terms(self, vals, sl, hold=hold, eff_amp=0.0)
        if eff_amp:
            form, k = split_shape(self.shape)
            pt, _ = self.muons(vals, sl)
            w = w * factor(form, eff_amp, pt[k].detach(), torch.abs(torch.asinh((self.ch.sh_p, self.ch.sh_n)[k][sl])))
        return w, s, chi, clo, q
