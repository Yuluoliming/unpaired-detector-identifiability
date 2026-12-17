# -*- coding: utf-8 -*-
"""Probe: validate the copied anchor fit against dimuon_anchor's summary.json.

Builds the inclusive mass histogram of the dimuon_pairs_v1 dataset for J/psi and
Upsilon(1S) (dataset preselection pT>3.5, |eta|<2.4, OS) and for Z with both muons
pT>20, then fits with code/t4_anchorfit.py.  The J/psi and Upsilon numbers must
reproduce results/anchoring/summary.json (mu = 3.092916 +- 0.000074 and
9.446921 +- 0.000424); the Z reference there has no pT cut, so it is not comparable.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t4_anchorfit as af  # noqa: E402

DSET = r"D:\otus_program_data\dimuon_anchor\datasets\dimuon_pairs_v1"


def main():
    t0 = time.time()
    shards = sorted(f for f in os.listdir(DSET) if f.startswith("part-") and f.endswith(".npz"))
    hist = {k: np.zeros(len(af.REGIONS[k]["m_edges"]) - 1, dtype=np.int64) for k in af.REGIONS}
    n_pair = 0
    for i, sh in enumerate(shards):
        z = np.load(os.path.join(DSET, sh))
        m = z["m"]
        pt1, pt2 = z["pt1"].astype(np.float64), z["pt2"].astype(np.float64)
        n_pair += m.size
        for k, spec in af.REGIONS.items():
            lo, hi = af.M_LO[k], af.M_HI[k]
            keep = (m >= lo) & (m < hi)
            if k == "z":
                keep &= (pt1 > 20.0) & (pt2 > 20.0)
            im = np.searchsorted(spec["m_edges"], m[keep], side="right") - 1
            ok = (im >= 0) & (im < hist[k].size)
            hist[k] += np.bincount(im[ok], minlength=hist[k].size)
        print("  %2d/%d %s  pairs=%d  %.1fs" % (i + 1, len(shards), sh, n_pair, time.time() - t0), flush=True)

    out = {"n_pairs": int(n_pair), "read_s": round(time.time() - t0, 1), "fits": {}}
    for k in af.REGIONS:
        r = af.fit_hist(hist[k], af.REGIONS[k], af.KIND[k], tag=k, pdg=af.PDG[k])
        out["fits"][k] = r
        print(k, json.dumps({kk: r.get(kk) for kk in ("n_window", "converged", "mu", "mu_err", "sigma")}))
    out["anchor_reference"] = {"jpsi_mu": 3.092916, "jpsi_mu_err": 0.000074,
                               "ups1s_mu": 9.446921, "ups1s_mu_err": 0.000424}
    print("total %.1fs" % (time.time() - t0))
    return out


if __name__ == "__main__":
    res = main()
    p = os.path.join(HERE, "..", "verify", "T4", "E1_probe_anchorfit.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print("wrote", p)
