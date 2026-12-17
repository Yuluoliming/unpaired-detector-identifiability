# -*- coding: utf-8 -*-
"""otus_analysis.network.grid -- grids, indices and constants of the network route.

The unknown vector of step two (probes/2026-12-03_network_step2/ns_step2.py) holds 9,312 numbers:
    E   4,608   the scale offset of a muon's curvature on the fine grid (48 eta rows x 96 phi columns)
    O   4,608   the charge-odd offset on the fine grid; it enters as q (pT / 45) O
    K      48   the stretch of the kernel's random part, by fine eta row
    L      48   the energy loss [GeV], entering as -L / pT, by fine eta row
Step one (nw_closed_form, nc_gn, nj_joint) had E and O only: 9,216 numbers.
Fine grid: eta rows of 0.1 over [-2.4, 2.4], phi columns of 2 pi / 96 over [-pi, pi).
Coarse grid of the rows: 8 eta bins of 0.6 x 12 phi bins of pi / 6.  The phi row of a pair is its bin of
(eta+, phi+, eta-, phi-), 8 x 12 x 8 x 12 = 9,216 rows; the offset group of a row is
(eta+ bin, eta- bin, (phi- bin - phi+ bin) mod 12).

Replaces: the constants NEg, NPg, NG, NU, OFF, PRI, ETA_ROW, G_ROW (ns_step2), NE, NP, ETA_C (nw_closed_form),
NBIN, data_rows, groups_of (nc_chain), ie, jb, row_of (nd_data, ps_data), binned_of, corr (nw_train,
nw_closed_form), centred, corr_centred (nc_gn), and the width of O, np.where(|eta| < 1.2, 2e-3, 8e-3), that
eight probe files wrote out.
"""
import numpy as np
import torch

NE_FINE, NP_FINE = 48, 96
NG = NE_FINE * NP_FINE                      # cells of one field
NU = 2 * NG + 2 * NE_FINE                   # unknowns of step two
NU_STEP1 = 2 * NG                           # unknowns of step one
OFF = {"E": 0, "O": NG, "K": 2 * NG, "L": 2 * NG + NE_FINE}
NE, NP = 8, 12                              # coarse eta and phi bins of the rows
NBIN = NE * NP * NE * NP
ETA_C = -2.4 + (np.arange(NE_FINE) + 0.5) * 0.1        # nw_closed_form.ETA_C: centres of the fine eta rows
ETA_ROW = -2.35 + 0.1 * np.arange(NE_FINE)              # ns_step2.ETA_ROW: the same centres, written another way
G_ROW = np.minimum((np.abs(ETA_ROW) / 0.6).astype(int), 3)   # the layer's |eta| group of a fine eta row
M_MU = 0.1056583745
PT_REF = 45.0                               # O enters as q (pT / 45) O
ETA_SPLIT = 1.2                             # |eta| below which O has the barrel width
WIDTH_E = 2e-3                              # E, every row
WIDTH_O_BARREL, WIDTH_O_ENDCAP = 2e-3, 8e-3
PRIOR_K, PRIOR_L = 0.15, 3e-3               # ns_step2.PRI


def o_width(eta=None):
    """Width of O by fine eta row: 2e-3 inside |eta| < 1.2, 8e-3 outside (default: the 48 rows, ETA_C)."""
    eta = ETA_C if eta is None else np.asarray(eta, dtype=np.float64)
    return np.where(np.abs(eta) < ETA_SPLIT, WIDTH_O_BARREL, WIDTH_O_ENDCAP)


def scale_vector(step=2):
    """The scale of the solvers' stop line (largest move / scale): E 2e-3; O by row; step two adds K 0.15 and
    L 3e-3 (nj_joint.SCALE for step one, ns_step2.SCALE for step two)."""
    s = np.concatenate([np.full(NG, WIDTH_E), np.repeat(o_width(), NP_FINE)])
    if step == 1:
        return s
    if step != 2:
        raise ValueError("step is 1 or 2")
    return np.concatenate([s, np.full(NE_FINE, PRIOR_K), np.full(NE_FINE, PRIOR_L)])


def fine_cell(eta, phi):
    """Fine cell of a muon, eta row x 96 + phi column (ns_step2.Chain2); numpy arrays or torch tensors."""
    if isinstance(eta, torch.Tensor):
        return (torch.clamp(((eta + 2.4) * (48 / 4.8)).to(torch.int64), 0, 47) * 96
                + torch.clamp(((phi + np.pi) * (96 / (2.0 * np.pi))).to(torch.int64), 0, 95))
    eta, phi = np.asarray(eta, dtype=np.float64), np.asarray(phi, dtype=np.float64)
    return (np.clip(((eta + 2.4) * (48 / 4.8)).astype(np.int64), 0, 47) * 96
            + np.clip(((phi + np.pi) * (96 / (2.0 * np.pi))).astype(np.int64), 0, 95))


def eta_bin(e):
    """Coarse eta bin, 0 to 7 (nd_data.ie, ps_data.ie)."""
    return np.clip(np.floor((e + 2.4) / 0.6).astype(np.int64), 0, NE - 1)


def phi_bin(f):
    """Coarse phi bin, 0 to 11 (nd_data.jb, ps_data.jb)."""
    return np.clip(np.floor((f + np.pi) / (np.pi / 6.0)).astype(np.int64), 0, NP - 1)


def row_of(e_p, f_p, e_n, f_n):
    """Phi row of a pair from the directions of mu+ and mu- (nd_data.row_of, ps_data.row_of)."""
    return ((eta_bin(e_p) * NP + phi_bin(f_p)) * NE + eta_bin(e_n)) * NP + phi_bin(f_n)


def row_parts(rows):
    """(eta+ bin, phi+ bin, eta- bin, phi- bin) of phi rows."""
    return np.unravel_index(np.asarray(rows), (NE, NP, NE, NP))


def groups_of(bins):
    """Offset group of each phi row: one per (eta+, eta-, (phi- - phi+) mod 12) that occurs (nc_chain.groups_of).
    -> group index of every row, number of groups."""
    iep, jp, ien, jn = np.unravel_index(bins, (NE, NP, NE, NP))
    _, g = np.unique((iep * NE + ien) * NP + (jn - jp) % NP, return_inverse=True)
    return g, int(g.max()) + 1


def data_rows(sums):
    """Window sums (s0, s1, s2, t0, t1, t2) of the data -> weight sum, window mean, variance of the mean (nc_chain.data_rows)."""
    s0, s1, s2, t0, t1, t2 = (sums[..., k] for k in range(6))
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = s1 / s0
        var = (t2 - 2.0 * mean * t1 + mean * mean * t0) / (s0 * s0)
    return s0, mean, var


def binned_of(a):
    """Average of a 48 x 96 field over the 8 x 12 coarse bins (nw_train.binned_of)."""
    return a.reshape(NE, 6, NP, 8).mean(axis=(1, 3))


def centred(a):
    """Each eta row with its phi mean removed (nc_gn.centred)."""
    return a - a.mean(axis=1, keepdims=True)


def corr(a, b):
    """(correlation, relative rms difference) of two maps after removing each row's phi mean
    (nw_closed_form.corr, nw_train.corr, nc_gn.corr_centred)."""
    a, b = centred(a), centred(b)
    return (float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b))),
            float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b * b))))


def split_fields(x):
    """The fields of an unknown vector of step one (E, O) or step two (E, O, K, L) as arrays: E, O 48 x 96."""
    x = np.asarray(x, dtype=np.float64)
    out = {"E": x[OFF["E"]:OFF["E"] + NG].reshape(NE_FINE, NP_FINE), "O": x[OFF["O"]:OFF["O"] + NG].reshape(NE_FINE, NP_FINE)}
    if x.size == NU:
        out["K"], out["L"] = x[OFF["K"]:OFF["K"] + NE_FINE], x[OFF["L"]:OFF["L"] + NE_FINE]
    elif x.size != NU_STEP1:
        raise ValueError("an unknown vector has {} or {} numbers, not {}".format(NU_STEP1, NU, x.size))
    return out
