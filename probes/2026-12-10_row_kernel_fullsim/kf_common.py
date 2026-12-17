# -*- coding: utf-8 -*-
"""Shared pieces of the row "kernel against the full simulation" (probe; see DESIGN.md)."""
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
ROOT = os.path.dirname(PROBES)
SIM = "D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1"
CACHE = "D:/otus_program_data/probe_cache/kernel_fullsim_2026-12-10"
SMOKE = os.environ.get("KF_SMOKE", "0") == "1"
SAMPLE = os.environ.get("KF_SAMPLE", "vt")               # vt: splits 1 and 2 (held out) ; all: the three splits
SPLITS = {"vt": (1, 2), "all": (0, 1, 2)}[SAMPLE]
TAG = "_" + SAMPLE + ("_smoke" if SMOKE else "")
PT_RANGE, ETA_MAX = (3.5, 200.0), 2.4                    # the kernel's declared range
NREP = 2 if SMOKE else 16                                # kernel worlds
SEED0 = 20262300 if not SMOKE else 885000                # seeds of this probe: SEED0 + r for the pair passes, SEED0 + 100 + k for part A
M_MU = 0.1056583745
COLS = ("event_index", "muon_index", "split", "nMuon", "gen_pt", "gen_eta", "gen_phi", "gen_charge",
        "reco_pt", "reco_eta", "reco_phi", "reco_charge")


def shards():
    ps = sorted(glob.glob(os.path.join(SIM, "part-*.npz")))
    return ps[:1] if SMOKE else ps


def good_muons(splits=SPLITS):
    """Rows of the splits that pass the muon definition of g3fit3.build_pool_z: caliber B', reco pT > 3.5 GeV,
    |reco eta| < 2.4, reco charge != 0.  -> dict of columns, and the number of rows read per split."""
    from otus_fastsim import caliber
    acc, nread = {k: [] for k in COLS}, {int(s): 0 for s in splits}
    for p in shards():
        with np.load(p) as z:
            sp = z["split"]
            sel = np.isin(sp, splits)
            for s in splits:
                nread[int(s)] += int((sp == s).sum())
            rows = {k: z[k][sel] for k in COLS + ("dR", "pass_dxy")}
        g = (caliber.mask_from_mapping(rows, "Bprime") & (rows["reco_pt"] > 3.5) & (np.abs(rows["reco_eta"]) < 2.4) & (rows["reco_charge"] != 0))
        for k in COLS:
            acc[k].append(rows[k][g])
    return {k: np.concatenate(v) for k, v in acc.items()}, nread


def in_range(pt, eta):
    return (pt >= PT_RANGE[0]) & (pt < PT_RANGE[1]) & (np.abs(eta) < ETA_MAX)


def mass(pt1, eta1, phi1, pt2, eta2, phi2):
    """Pair mass from the muons' pT, eta, phi (float64; the formula of g3fit3_gpu.chunk_entries)."""
    mm = M_MU * M_MU
    e1 = np.sqrt(pt1 * pt1 * np.cosh(eta1) ** 2 + mm)
    e2 = np.sqrt(pt2 * pt2 * np.cosh(eta2) ** 2 + mm)
    return np.sqrt(np.clip(2.0 * mm + 2.0 * (e1 * e2 - pt1 * pt2 * (np.cos(phi1 - phi2) + np.sinh(eta1) * np.sinh(eta2))), 0.0, None))
