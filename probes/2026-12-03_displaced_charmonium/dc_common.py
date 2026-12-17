# -*- coding: utf-8 -*-
"""Shared by dc_extract.py and dc_origin.py: the dimuon mass from (pT, eta, phi) of the two muons (probe)."""
import numpy as np

MU = 0.1056583745                                   # muon mass, GeV


def mass(pt1, eta1, phi1, pt2, eta2, phi2):
    """m^2 = 2 m_mu^2 + 2 (E1 E2 - p1.p2); inputs in float64."""
    e1 = np.sqrt((pt1 * np.cosh(eta1)) ** 2 + MU * MU)
    e2 = np.sqrt((pt2 * np.cosh(eta2)) ** 2 + MU * MU)
    dot = pt1 * pt2 * (np.cos(phi1 - phi2) + np.sinh(eta1) * np.sinh(eta2))
    return np.sqrt(np.maximum(2.0 * MU * MU + 2.0 * (e1 * e2 - dot), 0.0))
