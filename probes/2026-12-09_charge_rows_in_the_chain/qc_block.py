# -*- coding: utf-8 -*-
"""The charge rows as a block of the field solve (probe; closed worlds only; the chain needs CUDA, QC_CPU=1 maps it to the CPU for small pools).

Label: probe; my check, no second implementation.  Numbers not to be quoted.  Design: DESIGN.md of this folder.

What a row is (Z only).  A model pair has, after the kernel, the fields (E, O, K, L), as in ChainT.mass:
    1/pT(mu) = (1 + rp) / gpt,   rp = c + (1 + K)(r - c) + E + q (ptd / 45) O - L / ptd      (r the kernel's response)
    q   = 1/pT(+) - 1/pT(-)
    s_m = soft window (81, 101, tau 0.25 GeV) of the mass the chain computes (direction term included)
    c_hi = sigmoid((min(pT(+), pT(-)) - P) / tau_P), c_lo = 1 - c_hi          (P = 30 GeV)
    group g = (coarse eta bin of mu+) * 8 + (coarse eta bin of mu-), summed over phi: 64 groups x 2 classes = 128 rows
    row value  R = sum(w s_m c q) / sum(w s_m c)
No free offset (the level is the point), no background subtraction.
Row error: data part E[q^2] / N_eff from the DATA's sums (qc_data.py: sum s c, sum (s c)^2, sum s c q^2 only), plus the
model's own sampling variance of the row, taken at the reference point (the bare kernel; as nd_step2 takes the model's
share at the layer).  Rows enter when the data's sum s c and the model's effective number are both >= 400.
Derivative of a row through the chain (autograd), including the soft window and the soft class edge:
    dR = sum w [ d(s c q) - R d(s c) ] / sum(w s c),
so one scalar per class gives the per-pair gradient (each leaf entry belongs to one pair).
`hold` = membership (s and c) held at the point and not differentiated: only for the known answer KQ1.

The block has the interface of nd_step2.BlockD that the Gauss-Newton loop of vp_worlds.py uses (stats, stats_and_jac,
white, chi2, pseudo-data dict with y_r / w_r and empty y_mu, w_mu, y_v, w_v), so that vp_worlds.gn / normal /
add_noise work on a list of blocks that includes it.  The block never touches real charge-signed data: pseudo() is its
only source of row values.
"""
import contextlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
if "--smoke" in sys.argv:
    os.environ["NC_SMOKE"] = "1"
import torch  # noqa: E402

if os.environ.get("QC_CPU") == "1":                       # wiring checks on the CPU: the modules write device("cuda") in one place
    _dev = torch.device
    torch.device = lambda *a, **k: _dev("cpu") if (a and a[0] == "cuda") else _dev(*a, **k)

sys.path.insert(0, os.path.join(PROBES, "2026-12-09_field_validation_sandbox"))
import vp_worlds as VW  # noqa: E402  (imports nt_run, gt_common, sp_prior)

R, M, ND, S2 = VW.R, VW.M, VW.ND, VW.S2
F64, DEV, T64, NU, NG, OFF = S2.F64, S2.DEV, VW.T64, VW.NU, VW.NG, VW.OFF
CHUNK = S2.CHUNK
M_MU = ND.C.M_MU
SIG = torch.sigmoid


class ChargeBlock:
    res = "Zq"

    def __init__(self, chain, data_npz, tau_p=0.5, pcut=30.0, lo=81.0, hi=101.0, tau=0.25, min_n=400.0):
        z = np.load(data_npz)
        taus = [float(t) for t in z["taus"]]
        it = int(np.argmin(np.abs(np.array(taus) - tau_p)))
        assert abs(taus[it] - tau_p) < 1e-12, "no data sums for tau_P = %s" % tau_p
        self.ch, self.tau_p, self.pcut, self.lo, self.hi, self.tau = chain, tau_p, pcut, lo, hi, tau
        self.S1d, self.S2d, self.Q2d = (np.asarray(z[k][it], dtype=np.float64).reshape(-1) for k in ("S1", "S2", "Q2"))
        self.g64 = chain.iep * 8 + chain.ien                    # group of every pair (the rows' eta bins; as the cached rows)
        self.hold, self.eff_amp, self.truth_x = False, 0.0, None
        with np.errstate(invalid="ignore", divide="ignore"):
            neff_d = self.S1d ** 2 / self.S2d
            self.var_d_all = (self.Q2d / self.S1d) / neff_d
        st = self.stats(None)
        neff_m = (st["S0_all"] ** 2 / torch.clamp(st["S2_all"], min=1e-300)).cpu().numpy()
        self.var_m_all = st["var_m_all"].cpu().numpy()
        ok = (self.S1d >= min_n) & (neff_m >= min_n) & np.isfinite(self.var_d_all) & (self.var_d_all > 0) & np.isfinite(self.var_m_all)
        self.used = np.flatnonzero(ok)
        self.nrow = int(self.used.size)
        self.tb = torch.as_tensor(self.used, device=DEV)
        lut = torch.full((128,), -1, dtype=torch.int64, device=DEV)
        lut[self.tb] = torch.arange(self.nrow, device=DEV)
        self.rid_of_row = lut
        self.w_r = T64(1.0 / (self.var_d_all[ok] + self.var_m_all[ok]))
        self.empty = torch.zeros(0, dtype=F64, device=DEV)

    # ---------------------------------------------------------------- the chain
    def chunks(self):
        return [slice(a, min(a + CHUNK, self.ch.n)) for a in range(0, self.ch.n, CHUNK)]

    def vals(self, x, sl):
        if x is None:
            return None
        if isinstance(x, str):
            return self.ch.gather(self.truth_x, sl) if self.truth_x is not None else self.ch.truth(sl, with_map=True)
        return self.ch.gather(x, sl)

    def muons(self, vals, sl):
        """pT and 1/pT of the positive and the negative muon (same formula as the chain's mass)."""
        ch = self.ch
        g = lambda a: a[sl]
        pt, inv = [], []
        for k, s in enumerate("pn"):
            r = g(getattr(ch, "r_" + s))
            if vals is None:
                rp = r
            else:
                E, O, K, L = vals[4 * k:4 * k + 4]
                c = g(getattr(ch, "c_" + s))
                rp = torch.where(g(getattr(ch, "corr_" + s)), c + (1.0 + K) * (r - c) + E + g(getattr(ch, "fo_" + s)) * O - L * g(getattr(ch, "ipt_" + s)), r)
            gp = g(getattr(ch, "gpt_" + s))
            pt.append(gp / (1.0 + rp))
            inv.append((1.0 + rp) / gp)
        return pt, inv

    def mass_from_pt(self, pt, sl):
        ch = self.ch
        mm = M_MU * M_MU
        e1 = torch.sqrt(pt[0] * pt[0] * ch.ch_p[sl] ** 2 + mm)
        e2 = torch.sqrt(pt[1] * pt[1] * ch.ch_n[sl] ** 2 + mm)
        return torch.sqrt(torch.clamp(2.0 * mm + 2.0 * (e1 * e2 - pt[0] * pt[1] * (ch.cdphi[sl] + ch.sh_p[sl] * ch.sh_n[sl])), min=0.0))

    def terms(self, vals, sl, hold=False, eff_amp=0.0):
        """-> w, s, c_hi, c_lo, q of the pairs of a slice (differentiable in the leaves of vals)."""
        ch = self.ch
        pt, inv = self.muons(vals, sl)
        m = ch.mass(vals, sl)
        s = SIG((m - self.lo) / self.tau) * SIG((self.hi - m) / self.tau)
        q = inv[0] - inv[1]
        chi = SIG((torch.minimum(pt[0], pt[1]) - self.pcut) / self.tau_p)
        if hold:
            s, chi = s.detach(), chi.detach()
        w = ch.w[sl]
        if eff_amp:                                              # a fake efficiency of the pseudo-data only (world Q3)
            w = w * (1.0 + eff_amp * 20.0 / pt[0].detach())
        return w, s, chi, 1.0 - chi, q

    def sums(self, x, eff_amp=0.0):
        """Per row (128): sum ws, ws q, (ws)^2, (ws)^2 q, (ws)^2 q^2 with ws = w s c."""
        S = torch.zeros((5, 128), dtype=F64, device=DEV)
        with torch.no_grad():
            for sl in self.chunks():
                w, s, chi, clo, q = self.terms(self.vals(x, sl), sl, eff_amp=eff_amp)
                g2 = 2 * self.g64[sl]
                for cls, c in ((0, chi), (1, clo)):
                    ws = w * s * c
                    for a, v in enumerate((ws, ws * q, ws * ws, ws * ws * q, ws * ws * q * q)):
                        S[a].index_add_(0, g2 + cls, v)
        return S

    def stats(self, x):
        eff = self.eff_amp if (isinstance(x, str) and x == "truth") else 0.0
        S = self.sums(x, eff)
        s0 = torch.clamp(S[0], min=1e-30)
        mean = S[1] / s0
        var_m = (S[4] - 2.0 * mean * S[3] + mean * mean * S[2]) / s0 ** 2
        out = {"R_all": mean, "S0_all": s0, "S2_all": S[2], "var_m_all": var_m}
        if hasattr(self, "tb"):
            out.update({"mean": mean[self.tb], "mu": self.empty, "v": self.empty})
        return out

    def stats_and_jac(self, x):
        ch = self.ch
        st = self.stats(x)
        R_, S0 = st["R_all"], st["S0_all"]
        J = torch.zeros((self.nrow, NU), dtype=F64, device=DEV)
        for sl in self.chunks():
            idx = ch.index(sl)
            leaves = [x[i].detach().clone().requires_grad_(True) for i in idx]
            w, s, chi, clo, q = self.terms(leaves, sl, hold=self.hold)
            g2 = 2 * self.g64[sl]
            rid, scal = [], []
            for cls, c in ((0, chi), (1, clo)):
                row = g2 + cls
                r_ = self.rid_of_row[row]
                rid.append(r_)
                scal.append(torch.sum((r_ >= 0).to(F64) * w * s * c * (q - R_[row]) / S0[row]))
            gr = [torch.autograd.grad(scal[0], leaves, retain_graph=True), torch.autograd.grad(scal[1], leaves)]
            for k in range(8):
                for cls in (0, 1):
                    ok = rid[cls] >= 0
                    J.index_put_((rid[cls][ok], idx[k][ok]), gr[cls][k][ok], accumulate=True)
            del leaves, gr, w, s, chi, clo, q
        return st, J, torch.zeros((0, NU), dtype=F64, device=DEV), torch.zeros((0, NU), dtype=F64, device=DEV)

    def white(self, V, w):
        """No free offset: the level is the point."""
        return V * torch.sqrt(w)[:, None] if V.dim() == 2 else V * torch.sqrt(w)

    def chi2(self, st, d):
        return [float(torch.sum(d["w_r"] * (d["y_r"] - st["mean"]) ** 2)), 0.0, 0.0]

    def pseudo(self, truth_x=None, w_scale=1.0):
        """Noise-free pseudo-data at the closed world's truth (a field vector; None = bare kernel)."""
        self.truth_x = truth_x
        st = self.stats("truth" if truth_x is not None else None)
        self.truth_x = None if truth_x is None else truth_x
        return {"y_r": st["mean"].clone(), "w_r": self.w_r * w_scale, "y_mu": self.empty, "w_mu": self.empty, "y_v": self.empty, "w_v": self.empty}

    def zeroed(self, d):
        e = dict(d)
        e["w_r"] = torch.zeros_like(d["w_r"])
        return e


class BlockQ(VW.BlockV):
    """BlockV (closed-world truth = a field vector) with an optional fake efficiency in the truth statistics only (world Q3)."""
    eff_amp = 0.0

    def stats(self, x):
        if isinstance(x, str) and x == "truth" and self.eff_amp:
            ch = self.ch
            saved = ch.w
            k = self.ch.gather(self.truth_x, slice(None)) if self.truth_x is not None else ch.truth(slice(None), with_map=True)
            ptp = ch.gpt_p / (1.0 + torch.where(ch.corr_p, ch.c_p + (1.0 + k[2]) * (ch.r_p - ch.c_p) + k[0] + ch.fo_p * k[1] - k[3] * ch.ipt_p, ch.r_p))
            ch.w = saved * (1.0 + self.eff_amp * 20.0 / ptp)
            try:
                return super().stats(x)
            finally:
                ch.w = saved
        return super().stats(x)


def readings33():
    """33 readings: scale, K, L, phi-average of O per coarse eta bin (8 each), the common phi-and-eta average of O."""
    A = np.zeros((33, NU))
    NPg = S2.NPg
    for be in range(8):
        rows = np.arange(be * 6, be * 6 + 6)
        cells = (rows[:, None] * NPg + np.arange(NPg)[None, :]).reshape(-1)
        A[be, cells] = 1.0 / cells.size
        A[8 + be, OFF["K"] + rows] = 1.0 / 6.0
        A[16 + be, OFF["L"] + rows] = 1.0 / 6.0
        A[24 + be, NG + cells] = 1.0 / cells.size
    A[32] = A[24:32].mean(axis=0)
    return T64(A)
