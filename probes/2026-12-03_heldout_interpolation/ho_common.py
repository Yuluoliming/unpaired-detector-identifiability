# -*- coding: utf-8 -*-
"""Shared definitions of the held-out interpolation probe (probe, sandbox; numbers are not results)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CACHE = "D:/otus_program_data/probe_cache/heldout_2026-12-03"
DATADIR = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets")
sys.path.insert(0, os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"))

# region: (lo, hi, data bin, fine factor, kind)
REGIONS = {
    "Jpsi": (2.70, 3.50, 0.005, 5, "onia"),
    "psi2S": (3.40, 4.00, 0.005, 5, "onia"),
    "Ups": (8.90, 10.90, 0.020, 5, "onia"),
    "Z": (60.0, 120.0, 0.5, 5, "Z"),
}
ONIA_CELLS = (2, 3, 7, 8, 12, 13, 17, 18)
Z_CELLS = (4, 8, 9, 13, 14)
# pair-pT bins (reconstructed pair pT) used for the Upsilon pT reweighting
PTE = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 80, 100, 150, 1000.0])
NPT = PTE.size - 1
POLES = {"Jpsi": 3.0969, "psi2S": 3.6861, "Y1S": 9.4603, "Y2S": 10.02326, "Y3S": 10.3552, "Z": 91.1876}
WINS = {"Jpsi": (2.95, 3.25)}  # hard window used by the data-count check


def edges(reg, fine=False):
    lo, hi, w, f, _ = REGIONS[reg]
    n = int(round((hi - lo) / w))
    return np.linspace(lo, hi, n * (f if fine else 1) + 1)
