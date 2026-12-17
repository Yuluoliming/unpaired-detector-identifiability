# -*- coding: utf-8 -*-
"""The weight of a row of the J/psi gun sample from the recipe written by jpsi_weights.py (probe).

    w = (pT_pre / 30)^4  x  exp(s0 - n0 x - c x^2 / 2)  x  table[softer muon pT, harder muon pT, |y| of the pair]
x = ln(pT_pre / 30 GeV); pT_pre and y_pre are those of the J/psi before the decay; below 22 GeV the index stays
at its value at 22 GeV.  Zero for a softer muon below 8 GeV or a harder muon below 13 GeV.
"""
import numpy as np


def load_recipe(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _bin(edges, x):
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)


def weight(rec, pt_pre, absy_pre, mu_lo, mu_hi, absy):
    par, xl = rec["par"], float(rec["x_low"])
    yb = _bin(rec["y_edges"], absy_pre)
    s0, n0, c = par[yb, 0], par[yb, 1], par[yb, 2]
    x = np.log(pt_pre / float(rec["base_pt"]))
    xm = np.maximum(x, xl)
    lns = s0 - n0 * xm - 0.5 * c * xm * xm - (n0 + c * xl) * np.minimum(x - xl, 0.0)
    e_lo, e_hi, e_y = rec["step4_edges_mu_lo"], rec["step4_edges_mu_hi"], rec["step4_edges_absy"]
    idx = (_bin(e_lo, mu_lo) * (len(e_hi) - 1) + _bin(e_hi, mu_hi)) * (len(e_y) - 1) + _bin(e_y, absy)
    w = (pt_pre / float(rec["base_pt"])) ** float(rec["base_power"]) * np.exp(lns) * rec["step4_table"][idx]
    return np.where((mu_lo >= rec["steps"][0]) & (mu_hi >= rec["steps"][1]), w, 0.0)


def variant_factor(rec, dphi, abs_eta_hi):
    """One more factor, data / model in (opening angle in phi, |eta| of the harder muon): a variant, not the main weight."""
    e_d, e_h = rec["variant_edges_dphi"], rec["variant_edges_abs_eta_hi"]
    return rec["variant_table"][_bin(e_d, dphi) * (len(e_h) - 1) + _bin(e_h, abs_eta_hi)]
