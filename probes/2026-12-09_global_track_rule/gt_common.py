# -*- coding: utf-8 -*-
"""Shared definitions of the rule "both muons have a global track" (probe; Ziqing 2026-12-09: "改，模型乘通过率").

The rule.  A pair is kept when both muons have a stored impact parameter: |dxy| < 50 cm and 0 < dxyErr < 10 cm.
    reason   in the open-data files dxy = -999 when the muon has no global track (AOD2NanoAOD.cc); the two guards are
             the ones of ds_rule.py (2026-12-03), so the J/psi, the psi(2S), the Upsilon and the Z use one condition.
    source   probes/2026-12-03_decay_point_selection/ds_rule.py; src/otus_fastsim/caliber.py (the kernel's sample B').
    not done the kernel's sample also asks |dxy| < 0.05 cm.  That cut is not put on the data: it cannot be put on the
             charmonium (a third of the J/psi decay off the beam line).  Its effect on the Z is a control (gt_run.py).
The pass probability of a muon (gt_pass.py): a table over charge, generated eta (48 bins of 0.1) and generated pT.
"""
import numpy as np

ETA_EDGES = np.linspace(-2.4, 2.4, 49)
PT_EDGES = np.array([3.5, 6.0, 8.0, 10.0, 13.0, 16.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0, 80.0, 1e9])
NETA, NPT = ETA_EDGES.size - 1, PT_EDGES.size - 1
NMIN = 400                 # fewer simulated muons than this in a bin: the bin takes a coarser level (see gt_pass.build_map)
M_MU = 0.1056583745
ONIA_CELLS = (2, 3, 7, 8, 12, 13, 17, 18)
Z_CELLS = (4, 8, 9, 13, 14, 19)


def muon_has_ip(dxy, err):
    return (np.abs(dxy) < 50.0) & (err > 0.0) & (err < 10.0)


def has_ip(dxy1, dxy2, err1, err2):
    return muon_has_ip(dxy1, err1) & muon_has_ip(dxy2, err2)


def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def mass(pt1, eta1, phi1, pt2, eta2, phi2, m=M_MU):
    e1, e2 = np.sqrt((pt1 * np.cosh(eta1)) ** 2 + m * m), np.sqrt((pt2 * np.cosh(eta2)) ** 2 + m * m)
    dot = pt1 * pt2 * (np.cos(phi1 - phi2) + np.sinh(eta1) * np.sinh(eta2))
    return np.sqrt(np.maximum(2.0 * m * m + 2.0 * (e1 * e2 - dot), 0.0))


def cell_of(pt1, eta1, pt2, eta2):
    """The project's cell of a pair: 5 * (class of the mean |eta|) + (class of the mean pT); -1 outside."""
    ie = np.searchsorted(np.array([0.6, 1.2, 1.8, 2.4]), 0.5 * (np.abs(eta1) + np.abs(eta2)), side="right")
    ip = np.searchsorted(np.array([5.0, 8.0, 15.0, 40.0, 200.0]), 0.5 * (pt1 + pt2), side="right")
    ok = (ie < 4) & (ip < 5) & (0.5 * (pt1 + pt2) >= 3.5)
    return np.where(ok, 5 * ie + ip, -1)


def map_index(pt, eta):
    ie = np.clip(np.searchsorted(ETA_EDGES, eta, side="right") - 1, 0, NETA - 1)
    ip = np.clip(np.searchsorted(PT_EDGES, pt, side="right") - 1, 0, NPT - 1)
    return ie, ip


def load_map(path):
    with np.load(path) as z:
        return np.asarray(z["p"], dtype=np.float64)          # [charge (0: negative, 1: positive), eta, pT]


def muon_pass(p, q, pt, eta):
    ie, ip = map_index(np.asarray(pt, dtype=np.float64), np.asarray(eta, dtype=np.float64))
    return p[(np.asarray(q) > 0).astype(np.int64), ie, ip]


def pair_pass(p, pt_pos, eta_pos, pt_neg, eta_neg):
    """Probability that both muons of an opposite-charge pair have a global track, the two taken as independent."""
    return muon_pass(p, 1, pt_pos, eta_pos) * muon_pass(p, -1, pt_neg, eta_neg)
