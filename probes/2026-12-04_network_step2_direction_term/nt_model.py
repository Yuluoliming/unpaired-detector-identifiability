# -*- coding: utf-8 -*-
"""The network route's model with the direction term written in.

Decision (Ziqing 2026-12-04): "写进，力臂固定" -- the term goes into the model of the network route, the lever arm is
fixed to the map measured in the full simulation, no new unknown.
Label: probe; my implementation (Fable), no second implementation.  Data readings made with it are not results.

The term.  In the full simulation the stored direction of a muon turns with its curvature error
(probes/2026-12-04_fullsim_direction_curvature).  The kernel (b0s_contwidth) draws its direction residual d_phi and
its momentum response independently, each from the full simulation's own distribution in the muon's cell
(b0s_contwidth.py, docstring: "d_eta and d_phi are drawn exactly as in B0eEmpirical"; b0e_empirical.py: the three
residual components "are sampled independently").  So the kernel has the simulation's TOTAL spread of d_phi and none
of its correlation with the momentum.  Written in:
    phi_stored = phi_gen + f x d_phi(kernel) + q x KB x r_p x rho / pT,        KB = 0.011392 GeV/cm (3.8 T)
    r_p(pT, |eta|)   the lever arm [cm] of the map below, at the generated pT and eta
    rho              the part of the relative shift of 1/pT that turns the direction
    f                the kernel's own direction residual shrunk to the part that is independent of the momentum, so
                     that the total spread stays the simulation's:  f = sigma_ind / sqrt(sigma_ind^2 + sigma_cor^2),
                     sigma_cor = KB r_p sigma(dpT/pT) / pT, the sigmas being central-68% half-widths of the same map
Choices that are mine (Fable), each with reason, source, effect and check in NOTE.md:
    main     rho = (1 + K)(r - c)   every random momentum error, the data's extra smearing K included ("all")
    control  rho = r - c            the kernel's own random part only ("sim")
    the deterministic parts of the response (the kernel's c, the fields E, O, L) do not turn the direction
    control  f = 1                  the term on top of the kernel's full direction residual (direction counted twice)
What the chain can do with it.  The cache keeps the pair's opening angle, not each muon's own d_phi:
    mass   D' = D_gen + f_pair (D_kernel - D_gen) + rotation(mu-) - rotation(mu+),
           f_pair^2 = (sigma_ind+^2 + sigma_ind-^2) / (sigma_tot+^2 + sigma_tot-^2)
    rows   generated phi plus the rotation; the kernel's own d_phi is left out of the row (as in the J/psi cache of
           2026-12-03; the Z cache took the kernel's phi for the positive muon and the generated phi for the
           negative one -- the effect of that difference is measured in nt_run.py, stage ka).
The row of a pair is not differentiable in the fields, so the rows are set at given fields (ChainT.point) and the
solve is done in two passes: rows from the kernel's own random part, solve; rows at that solution, solve again.

The map.  lever_arm_map.json: 8 classes of |eta| (width 0.3) x 10 bins of pT (5 to 100 GeV), written by write_map()
from fd_measure_maps.npz (sha256 below; fd_measure.py on the open-data record 12353, 11,577,396 prompt muons).
Lookup (fd_predict.lookup): the |eta| class of the muon, linear in ln pT between the bins' mean pT, constant outside.
"""
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
FD = os.path.join(PROBES, "2026-12-04_fullsim_direction_curvature")
sys.path.insert(0, FD)
import fd_forward as FF  # noqa: E402

ND, VR, P, DA, DS, S2 = FF.ND, FF.VR, FF.P, FF.DA, FF.DS, FF.S2
DEV, F64, CHUNK, NE, NP, KB, T64, SMOKE, TAG = FF.DEV, FF.F64, FF.CHUNK, FF.NE, FF.NP, FF.KB, FF.T64, FF.SMOKE, FF.TAG
MAP_JSON = os.path.join(HERE, "lever_arm_map.json")
MAP_NPZ = os.path.join(FD, "fd_measure_maps.npz")
MAP_SHA256 = "5477d7468491142b7b1ee209e991b372fdefc1897bc20e91035bc220a754da1b"
MAP_KEYS = ("eta_edges", "pt_edges", "mean_pt", "r_p_cm", "r_p_error_cm", "sigma_rel_pt", "sigma_dphi_independent", "n")
MAIN, CONTROL = "all", "sim"


def write_map():
    """lever_arm_map.json from the measured maps (checked against the recorded sha256)."""
    sha = hashlib.sha256(open(MAP_NPZ, "rb").read()).hexdigest()
    assert sha == MAP_SHA256, "the measured maps are not the recorded file: %s" % sha
    m = np.load(MAP_NPZ)
    assert all(np.isfinite(m[k]).all() for k in MAP_KEYS)
    out = {"what": "full simulation, by |eta| class and pT bin: lever arm r_p [cm] of 'the stored direction follows the curvature error'; "
                   "central-68% half-width of the relative pT error; central-68% half-width of the part of d_phi that is independent of the curvature error [rad]",
           "source": {"file": "probes/2026-12-04_fullsim_direction_curvature/fd_measure_maps.npz", "sha256": sha, "script": "fd_measure.py",
                      "sample": "open-data record 12353 (DYJetsToLL, 2012 simulation), D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1, 11,577,396 prompt muons with a global track"},
           "lookup": "the muon's |eta| class (generated eta), linear in ln pT (generated pT) between the bins' mean pT, constant outside",
           "KB_GeV_per_cm": KB}
    out.update({k: m[k].tolist() for k in MAP_KEYS})
    json.dump(out, open(MAP_JSON, "w", encoding="utf-8"), indent=1)
    return out


def load_map():
    d = json.load(open(MAP_JSON, encoding="utf-8"))
    assert d["source"]["sha256"] == MAP_SHA256
    return {k: np.array(d[k], dtype=np.float64) for k in MAP_KEYS}


class ChainT(FF.Chain3):
    """Chain2 with the direction term written in.  mode: 'all' (main), 'sim' (control), 'off' (the model without it),
    'all+E' (exploratory control: the field E, i.e. the scale offset, turns the direction as well).
    split: the kernel's own direction residual of the pair times f_pair (main) or as it is (control)."""

    def __init__(self, path, maps, mode=MAIN, split=True):
        super().__init__(path, maps)
        z = np.load(path)
        ind = cor = 0.0
        for s in "pn":
            ae = np.abs(np.asarray(z["eg_" + s], dtype=np.float64))
            ind = ind + FF.lookup(maps, "sigma_dphi_independent", self.gpt_np[s], ae) ** 2
            cor = cor + (KB * self.lever_np[s] * FF.lookup(maps, "sigma_rel_pt", self.gpt_np[s], ae) / self.gpt_np[s]) ** 2
        self.sig_tot_np = np.sqrt(ind + cor)                 # the simulation's total spread of D_stored - D_gen of the pair [rad]
        self.split_np = np.sqrt(ind / (ind + cor))           # f_pair
        self.mode = mode
        self.set_split(split)

    def set_shrink(self, f=1.0):
        """The parent's single factor for the whole pool; it replaces the per-pair split (fd_forward.pool_regression calls it)."""
        super().set_shrink(f)
        self.split_on = False

    def set_split(self, on=True):
        """The kernel's own direction residual of the pair times f_pair (on) or as it is (off)."""
        if on:
            a = self.d_gen_np + self.split_np * (self.d_rec_np - self.d_gen_np)
            self.cos_a, self.sin_a = T64(np.cos(a)), T64(np.sin(a))
            self.split_on = True
        else:
            self.set_shrink(1.0)

    def vals_of(self, x, sl):
        if x is None:
            return None
        if isinstance(x, str):
            return self.truth(sl, with_map=(x == "truth"))
        return self.gather(x, sl)

    def rho(self, vals, sl, k, s):
        if self.mode != "all+E":
            return super().rho(vals, sl, k, s)
        g = (lambda a: a) if sl is None else (lambda a: a[sl])
        rho = g(getattr(self, "r_" + s)) - g(getattr(self, "c_" + s))
        if vals is None:
            return rho
        return torch.where(g(getattr(self, "corr_" + s)), rho * (1.0 + vals[4 * k + 2]) + vals[4 * k], rho)

    def rows(self, x=None):
        """Row of every pair: generated phi plus the rotation at x (None: the kernel's own random part; a field
        vector; 'truth' or 'layer': the closed world's values).  Mode 'off': the generated phi alone."""
        out = torch.empty(self.n, dtype=torch.int64, device=DEV)
        jbin = lambda ph: torch.clamp(torch.floor((ph + math.pi) / (math.pi / 6.0)).to(torch.int64), 0, NP - 1)
        with torch.no_grad():
            for a in range(0, self.n, CHUNK):
                sl = slice(a, min(a + CHUNK, self.n))
                fp, fn = self.pg_p[sl], self.pg_n[sl]
                if self.mode != "off":
                    dp, dn = self.rotation(self.vals_of(x, sl), sl)
                    fp, fn = FF.wrap_t(fp + dp), FF.wrap_t(fn + dn)
                out[sl] = ((self.iep[sl] * NP + jbin(fp)) * NE + self.ien[sl]) * NP + jbin(fn)
        return out

    def point(self, x=None):
        """Set the rows of the chain to those at x (mode 'off': the cached rows); returns the number of pairs whose row changed."""
        new = self.row0 if self.mode == "off" else self.rows(x)
        changed = int((new != self.bin).sum())
        self.bin = new
        return changed

    def mass_shift(self, x):
        """Weighted rms of (mass of this chain) - (mass of the chain without the term) over the pairs [GeV], and of its relative size."""
        s0 = s1 = s2 = 0.0
        with torch.no_grad():
            for a in range(0, self.n, CHUNK):
                sl = slice(a, min(a + CHUNK, self.n))
                vals = self.vals_of(x, sl)
                m1, m0 = self.mass(vals, sl), S2.Chain2.mass(self, vals, sl)
                w = self.w[sl]
                s0 += float(w.sum())
                s1 += float((w * (m1 - m0) ** 2).sum())
                s2 += float((w * ((m1 - m0) / m0) ** 2).sum())
        return math.sqrt(s1 / s0), math.sqrt(s2 / s0)

    def direction_noise(self):
        """Per pair (numpy): the kernel's own D_kernel - D_gen, and the rotation of D by the term (kernel's random part)."""
        rot = np.empty(self.n)
        mode, self.mode = self.mode, "sim"
        with torch.no_grad():
            for a in range(0, self.n, CHUNK):
                sl = slice(a, min(a + CHUNK, self.n))
                dp, dn = self.rotation(None, sl)
                rot[sl] = (dn - dp).cpu().numpy()
        self.mode = mode
        return self.d_rec_np - self.d_gen_np, rot


def build_chain(res, maps, mode=MAIN, split=True):
    """The chain of one resonance.  J/psi: the model weight times the pass rate of ds_apply.py (run 'eps')."""
    path = ND.NJ.RES[res]["cache"]
    ch = ChainT(path, maps, mode, split)
    if res == "J":
        net, sc = P.load_net(os.path.join(DS, "ds_pass_net.pt"))
        k = DA.model_kinematics(path)
        ch.w = ch.w * T64(DA.eps_net(net, sc, k["D"], k["ptp"], k["ptn"], k["ep"], k["en"]))
    return ch


def build_blocks(chz, chj):
    """New blocks on the chains as they stand (their mode and rows): Z, and J/psi with the data rows of the rule
    'move phi to the decay point, drop the pairs that cannot be moved'."""
    return [ND.BlockD("Z", chain=chz), ND.BlockD("J", chain=chj, var="_rule")]


def set_model(blocks, mode, x_rows=None, split=True):
    """Switch existing blocks to a mode, a split and the rows at x_rows; the valid rows and groups of the blocks stay."""
    changed = []
    for B in blocks:
        B.ch.mode = mode
        if B.ch.split_on != bool(split):
            B.ch.set_split(split)
        changed.append(B.ch.point(x_rows))
        FF.repoint(B)
    return changed
