#!/usr/bin/env python
"""Provisional card-vs-CMS comparison on a small adapter output (shape check)."""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

for directory in ("scripts", "scripts_joint", "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts/paired"):
    sys.path[0:0] = [r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus", r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus\env", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus\experiments", r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus", r"C:\Users\AhrixMarin\Desktop\otus_program\src\otus", r"C:\Users\AhrixMarin\Desktop\otus_program\tests"]

from p1b_card_vs_cms import load_block, summarise  # noqa: E402


def main() -> int:
    card = summarise(load_block(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/pilot_delphes/paired/delphes_pilot_pairs.h5"), "z"),
                     "Delphes card (z)")
    cms = summarise(load_block(Path(sys.argv[1]), sys.argv[2]), "CMS sim (DY M>50)")
    for label, block in (("card", card), ("cms", cms)):
        pm, pmm = block["per_muon"], block["pair_mass"]
        print(f"{label}: pairs {block['n_pairs']:,}/{block['n_total']:,} | "
              f"per-muon std {pm['std']:.5f} MAD {pm['sigma_from_median']:.5f} "
              f"68% {pm['half_68']:.5f} | pair-mass std {pmm['std']:.5f} "
              f"MAD {pmm['sigma_from_median']:.5f}")
    print(f"ratio cms/card: std {cms['per_muon']['std']/card['per_muon']['std']:.3f} | "
          f"MAD {cms['per_muon']['sigma_from_median']/card['per_muon']['sigma_from_median']:.3f} | "
          f"68% {cms['per_muon']['half_68']/card['per_muon']['half_68']:.3f} | "
          f"pair-mass MAD {cms['pair_mass']['sigma_from_median']/card['pair_mass']['sigma_from_median']:.3f}")
    print(f"card extra-muon fraction {card['fraction_events_with_extra_muons']:.4f} | "
          f"cms {cms['fraction_events_with_extra_muons']:.4f}")
    print()
    print("per-muon sigma_MAD by truth pT bin")
    for a, b in zip(card["per_muon_by_pt"], cms["per_muon_by_pt"]):
        print(f"  pT {a['low']:5.1f}-{a['high']:<7.1f} card {a['sigma_from_median']:.5f} "
              f"(n={a['n']:,}) | cms {b['sigma_from_median']:.5f} (n={b['n']:,}) | "
              f"ratio {b['sigma_from_median']/a['sigma_from_median']:.3f}")
    print("per-muon sigma_MAD by |eta| bin")
    for a, b in zip(card["per_muon_by_eta"], cms["per_muon_by_eta"]):
        print(f"  |eta| {a['low']:.1f}-{a['high']:.1f} card {a['sigma_from_median']:.5f} "
              f"(n={a['n']:,}) | cms {b['sigma_from_median']:.5f} (n={b['n']:,}) | "
              f"ratio {b['sigma_from_median']/a['sigma_from_median']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
