#!/usr/bin/env python
"""Inspect the adapter's CMS pair package: is the selected pair the resonance pair?"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

PATH = Path(sys.argv[1] if len(sys.argv) > 1 else
            r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes\opendata\DYJetsToLL_pairs_500k.h5")
SAMPLE = sys.argv[2] if len(sys.argv) > 2 else "DYJetsToLL"


def mass_of(values: np.ndarray) -> np.ndarray:
    total = values.sum(axis=-2)
    return np.sqrt(np.maximum(total[..., 3] ** 2 - np.sum(total[..., :3] ** 2, axis=-1), 0.0))


with h5py.File(PATH, "r") as handle:
    group = handle[SAMPLE]
    status = group["match_status"][:]
    extra = group["extra_reco_muons"][:]
    truth = group["truth"][:].astype(np.float64)
    reco = group["reco"][:].astype(np.float64)
    keep = status == 0
    mass_truth = mass_of(truth[keep])
    mass_reco = mass_of(reco[keep])
    pt_truth = np.hypot(truth[keep][..., 0], truth[keep][..., 1])
    pt_reco = np.hypot(reco[keep][..., 0], reco[keep][..., 1])
    ratio = np.log(pt_reco / pt_truth).ravel()
    print(f"events {len(status):,} | both {int(keep.sum()):,} | extra>0 {float((extra > 0).mean()):.4f}")
    print(f"truth pair mass: mean {mass_truth.mean():.2f} median {np.median(mass_truth):.2f} "
          f"std {mass_truth.std():.2f}")
    for low, high in ((0, 50), (50, 70), (70, 110), (110, 200), (200, 1000)):
        frac = float(np.mean((mass_truth >= low) & (mass_truth < high)))
        print(f"   truth mass in [{low:4d},{high:4d}) GeV: {frac:.4f}")
    print(f"reco  pair mass: mean {mass_reco.mean():.2f} std {mass_reco.std():.2f}")
    print(f"per-muon log ratio: mean {ratio.mean():+.5f} std {ratio.std():.5f} "
          f"68% half {0.5 * (np.percentile(ratio, 84) - np.percentile(ratio, 16)):.5f} "
          f"sigma_MAD {1.4826 * np.median(np.abs(ratio - np.median(ratio))):.5f}")
    print(f"truth muon pT: median {np.median(pt_truth):.2f} GeV | reco muon pT median "
          f"{np.median(pt_reco):.2f} GeV")
    print(f"pair log-mass ratio std {np.std(np.log(mass_reco / mass_truth)):.5f}")
