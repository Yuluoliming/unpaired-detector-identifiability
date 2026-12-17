# -*- coding: utf-8 -*-
"""Probe: what are the rows on which the known answer K3 of ZTG1-r failed?

K3: in rows without a radiated photon, the final muon of charge -1 has the pT of the negative muon before
radiation (relative 1e-5), except in fewer than 1e-3 of those rows.  Measured: 2.68e-3 (616 of 229,690).
The line 1e-3 was a guess of mine, not derived from anything.  The task stopped there; nothing is changed in it.

Three readings on the same file (studies/ZTG1-r/work/ka_74100001.bin), no new events:
 a  in the exceptional rows, does the final negative muon carry the pT of the POSITIVE muon before radiation?
    (That would be a swap of the charges - the thing K3 is there to catch.)
 b  in the exceptional rows, is the final muon softer than before radiation (energy went somewhere), and does
    the pair after radiation fall short of the boson?
 c  the same count for the positive muon, and the count of rows in which the pair is short of the boson by more
     than 1e-3 of its energy although no photon is counted.

usage: python -B k3_diagnosis.py
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MMU = 0.1056583745


def energy(pt, eta):
    return np.sqrt((pt * np.cosh(eta)) ** 2 + MMU * MMU)


def main():
    v = np.fromfile(os.path.join(ROOT, "studies", "ZTG1-r", "work", "ka_74100001.bin"), dtype=np.float32).reshape(-1, 22).astype(np.float64)
    nog = v[:, 12] == 0
    neg1 = v[:, 6] < 0
    pt_neg, eta_neg = np.where(neg1, v[:, 3], v[:, 7]), np.where(neg1, v[:, 4], v[:, 8])
    pt_pos, eta_pos = np.where(neg1, v[:, 7], v[:, 3]), np.where(neg1, v[:, 8], v[:, 4])
    rel = lambda a, b: np.abs(a - b) / b
    off_neg, off_pos = nog & (rel(pt_neg, v[:, 16]) > 1e-5), nog & (rel(pt_pos, v[:, 19]) > 1e-5)
    swap = off_neg & (rel(pt_neg, v[:, 19]) < 1e-5)
    e_final = energy(pt_neg, eta_neg) + energy(pt_pos, eta_pos)
    e_born = energy(v[:, 16], v[:, 17]) + energy(v[:, 19], v[:, 20])
    short = (e_born - e_final) > 1e-3 * e_born
    exc = off_neg | off_pos
    res = {"rows": int(v.shape[0]), "rows_without_a_photon": int(nog.sum()),
           "negative_muon_differs": int(off_neg.sum()), "positive_muon_differs": int(off_pos.sum()), "either_differs": int(exc.sum()),
           "a_final_negative_muon_has_the_pt_of_the_positive_one_before_radiation": int(swap.sum()),
           "b_exceptional_rows_where_the_final_muon_is_softer": int((off_neg & (pt_neg < v[:, 16])).sum()),
           "b_exceptional_rows_where_the_pair_is_short_of_the_boson_by_1e-3": int((exc & short).sum()),
           "c_rows_without_a_photon_where_the_pair_is_short_by_1e-3": int((nog & short).sum()),
           "c_of_those_not_exceptional": int((nog & short & ~exc).sum()),
           "median_energy_lost_in_the_exceptional_rows_GeV": float(np.median((e_born - e_final)[exc])),
           "share_of_rows_without_a_photon_that_are_exceptional": float(exc.sum() / nog.sum())}
    print(json.dumps(res, indent=1))
    with open(os.path.join(HERE, "k3_diagnosis.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
